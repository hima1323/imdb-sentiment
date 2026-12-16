"""Fine-tuning DistilBERT (Sanh et al., 2019) for binary sentiment.

Many IMDB reviews are longer than 512 tokens. Following Sun et al. (2019), "How to
Fine-Tune BERT for Text Classification", long reviews keep their first ``head`` and last
``max_len - head - 2`` tokens, because the verdict usually sits at the start or the end.
Training is a plain PyTorch loop: AdamW, linear warm-up and decay, gradient clipping,
mixed precision on CUDA and optional gradient accumulation for small GPUs.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from .base import SentimentModel

DEFAULT_CHECKPOINT = "distilbert-base-uncased"


def head_tail_ids(ids: list[int], max_len: int, head: int, cls_id: int, sep_id: int) -> list[int]:
    """Truncate token ids to ``max_len`` including [CLS] and [SEP], keeping head and tail."""
    budget = max_len - 2
    if len(ids) > budget:
        head = min(head, budget)
        tail = budget - head
        ids = ids[:head] + (ids[-tail:] if tail else [])
    return [cls_id, *ids, sep_id]


class DistilBertSentiment(SentimentModel):
    name = "distilbert"
    display_name = "DistilBERT (fine-tuned)"

    def __init__(
        self, model, tokenizer, max_len: int = 512, head: int = 128, device=None, info=None
    ):
        from .device import pick_device

        self.model = model
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.head = head
        self.device = device or pick_device()
        self.model.to(self.device).eval()
        self.info = info or {}

    # ----- encoding -------------------------------------------------------------------
    def encode(self, texts) -> list[list[int]]:
        tok = self.tokenizer
        raw = tok(
            list(texts),
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False,
            verbose=False,
        )["input_ids"]
        return [
            head_tail_ids(r, self.max_len, self.head, tok.cls_token_id, tok.sep_token_id)
            for r in raw
        ]

    def _collate(self, seqs: list[list[int]]):
        import torch

        width = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), width), self.tokenizer.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), width), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s)
            mask[i, : len(s)] = 1
        return ids.to(self.device), mask.to(self.device)

    def _positive_logit(self, logits):
        # Two-class head: log-odds of positive vs negative.
        return logits[:, 1] - logits[:, 0]

    # ----- training ---------------------------------------------------------------------
    @classmethod
    def fit(
        cls,
        train_texts,
        train_labels,
        val_texts,
        val_labels,
        checkpoint: str = DEFAULT_CHECKPOINT,
        epochs: int = 2,
        batch_size: int = 16,
        grad_accum: int = 1,
        lr: float = 2e-5,
        weight_decay: float = 0.01,
        warmup_ratio: float = 0.06,
        max_len: int = 512,
        head: int = 128,
        device: str = "auto",
        seed: int = 13,
        model=None,
        tokenizer=None,
        save_dir: str | Path | None = None,
        verbose: bool = True,
    ) -> DistilBertSentiment:
        """Fine-tune. ``model``/``tokenizer`` can be passed in (the tests use a tiny one)."""
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        from .device import autocast_dtype, pick_device, seed_everything

        seed_everything(seed)
        dev = pick_device(device)
        tokenizer = tokenizer or AutoTokenizer.from_pretrained(checkpoint)
        model = model or AutoModelForSequenceClassification.from_pretrained(
            checkpoint,
            num_labels=2,
            id2label={0: "negative", 1: "positive"},
            label2id={"negative": 0, "positive": 1},
        )
        self = cls(model, tokenizer, max_len=max_len, head=head, device=dev)
        model.train()

        enc = self.encode(train_texts)
        labels = np.asarray(train_labels)
        no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
        groups = [
            {
                "params": [p for n, p in model.named_parameters() if not n.endswith(no_decay)],
                "weight_decay": weight_decay,
            },
            {
                "params": [p for n, p in model.named_parameters() if n.endswith(no_decay)],
                "weight_decay": 0.0,
            },
        ]
        opt = torch.optim.AdamW(groups, lr=lr)
        updates_per_epoch = math.ceil(len(enc) / (batch_size * grad_accum))
        total = max(1, updates_per_epoch * epochs)
        warmup = int(total * warmup_ratio)

        def schedule(step: int) -> float:
            if step < warmup:
                return (step + 1) / max(1, warmup)
            return max(0.0, (total - step) / max(1, total - warmup))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, schedule)
        amp = autocast_dtype(dev)
        scaler = torch.amp.GradScaler("cuda", enabled=amp == torch.float16)
        rng = np.random.default_rng(seed)
        best_acc, history = -1.0, []
        best_state = None
        start = time.perf_counter()
        for epoch in range(1, epochs + 1):
            model.train()
            order = rng.permutation(len(enc))
            running, seen = 0.0, 0
            opt.zero_grad(set_to_none=True)
            for b, s in enumerate(range(0, len(order), batch_size)):
                idx = order[s : s + batch_size]
                ids, mask = self._collate([enc[i] for i in idx])
                y = torch.tensor(labels[idx], device=dev)
                with torch.autocast(dev.type, dtype=amp, enabled=amp is not None):
                    loss = model(input_ids=ids, attention_mask=mask, labels=y).loss / grad_accum
                scaler.scale(loss).backward()
                if (b + 1) % grad_accum == 0 or s + batch_size >= len(order):
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
                running += float(loss.detach()) * grad_accum * len(idx)
                seen += len(idx)
                if verbose and (b + 1) % 200 == 0:
                    print(f"  epoch {epoch} batch {b + 1}: loss {running / seen:.4f}")
            model.eval()
            val_acc = float((self.predict(val_texts) == np.asarray(val_labels)).mean())
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": round(running / seen, 4),
                    "val_accuracy": round(val_acc, 4),
                }
            )
            if verbose:
                print(
                    f"  epoch {epoch}: train loss {running / seen:.4f}, val accuracy {val_acc:.4f}"
                )
            if val_acc > best_acc:
                best_acc = val_acc
                if save_dir is not None:
                    self.info = {"history": history}
                    self.save(save_dir)
                else:
                    best_state = {
                        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                    }
        if save_dir is not None:
            loaded = cls.load(save_dir, device=str(dev))
            self.model = loaded.model
        elif best_state is not None:
            model.load_state_dict(best_state)
        self.model.eval()
        self.info = {
            "history": history,
            "best_val_accuracy": round(best_acc, 4),
            "device": str(dev),
            "checkpoint": checkpoint,
            "max_len": max_len,
            "head": head,
            "train_seconds": round(time.perf_counter() - start, 1),
        }
        if save_dir is not None:
            self.save(save_dir)
        return self

    # ----- inference --------------------------------------------------------------------
    def predict_proba(self, texts, batch_size: int = 64) -> np.ndarray:
        import torch

        from .device import autocast_dtype

        texts = list(texts)
        if not texts:
            return np.zeros(0, dtype=np.float32)
        enc = self.encode(texts)
        order = np.argsort([len(e) for e in enc])  # similar lengths -> less padding
        out = np.zeros(len(texts), dtype=np.float32)
        amp = autocast_dtype(self.device)
        with torch.no_grad():
            for s in range(0, len(order), batch_size):
                idx = order[s : s + batch_size]
                ids, mask = self._collate([enc[i] for i in idx])
                with torch.autocast(self.device.type, dtype=amp, enabled=amp is not None):
                    logits = self.model(input_ids=ids, attention_mask=mask).logits
                out[idx] = torch.sigmoid(self._positive_logit(logits.float())).cpu().numpy()
        return out

    def gradient_attributions(self, text: str, steps: int = 32):
        """Integrated gradients on the word-piece embeddings, mapped to character spans.

        The baseline keeps [CLS] and [SEP] and replaces every other token with [PAD].
        """
        import torch

        from .explain import integrated_gradients

        tok = self.tokenizer
        enc = tok(text, truncation=True, max_length=self.max_len, return_offsets_mapping=True)
        ids = torch.tensor([enc["input_ids"]], device=self.device)
        mask = torch.ones_like(ids)
        emb_layer = self.model.get_input_embeddings()
        with torch.no_grad():
            embeds = emb_layer(ids)
            base_ids = ids.clone()
            special = torch.tensor(
                [[t in tok.all_special_ids for t in enc["input_ids"]]], device=self.device
            )
            base_ids[~special] = tok.pad_token_id
            baseline = emb_layer(base_ids)

        def forward(e):
            out = self.model(inputs_embeds=e, attention_mask=mask.repeat(e.shape[0], 1))
            return self._positive_logit(out.logits.float())

        scores = integrated_gradients(forward, embeds, baseline, steps)
        spans, kept = [], []
        for (s, e), sc, is_special in zip(
            enc["offset_mapping"], scores, special[0].tolist(), strict=True
        ):
            if not is_special and e > s:
                spans.append((s, e))
                kept.append(sc)
        return spans, np.asarray(kept, dtype=np.float32)

    # ----- persistence ------------------------------------------------------------------
    def save(self, directory: str | Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(directory)
        self.tokenizer.save_pretrained(directory)
        (directory / "imdb_sentiment.json").write_text(
            json.dumps({"max_len": self.max_len, "head": self.head, "info": self.info}, indent=2),
            encoding="utf-8",
        )
        return directory

    @classmethod
    def load(cls, directory: str | Path, device: str = "auto") -> DistilBertSentiment:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        from .device import pick_device

        directory = Path(directory) if Path(str(directory)).exists() else directory
        meta = {}
        meta_path = Path(directory) / "imdb_sentiment.json"
        if isinstance(directory, Path) and meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        model = AutoModelForSequenceClassification.from_pretrained(directory)
        tokenizer = AutoTokenizer.from_pretrained(directory)
        return cls(
            model,
            tokenizer,
            max_len=meta.get("max_len", 512),
            head=meta.get("head", 128),
            device=pick_device(device),
            info=meta.get("info"),
        )
