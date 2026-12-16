"""Bidirectional LSTM classifier trained from scratch.

Embedding -> BiLSTM (packed sequences, so padding is never read) -> concatenated masked
max- and mean-pooling over time -> dropout -> linear logit. Reviews are cut to the
first ``max_len`` tokens. Batches are bucketed by length, which makes CPU training
several times faster than random batches.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .base import SentimentModel
from .tokenise import Vocab, token_spans


@dataclass
class LSTMConfig:
    vocab_size: int = 40_000
    embed_dim: int = 200
    hidden_dim: int = 128
    num_layers: int = 1
    dropout: float = 0.4
    max_len: int = 400
    min_freq: int = 2


def _torch():
    import torch

    return torch


def build_network(cfg: LSTMConfig, vocab_size: int):
    torch = _torch()
    nn = torch.nn

    class BiLSTMClassifier(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, cfg.embed_dim, padding_idx=0)
            self.embed_dropout = nn.Dropout(cfg.dropout / 2)
            self.lstm = nn.LSTM(
                cfg.embed_dim,
                cfg.hidden_dim,
                num_layers=cfg.num_layers,
                batch_first=True,
                bidirectional=True,
                dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
            )
            self.dropout = nn.Dropout(cfg.dropout)
            self.out = nn.Linear(4 * cfg.hidden_dim, 1)

        def forward_embeds(self, embeds, lengths):
            packed = nn.utils.rnn.pack_padded_sequence(
                self.embed_dropout(embeds), lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            out, _ = self.lstm(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(
                out, batch_first=True, total_length=embeds.shape[1]
            )
            mask = (
                torch.arange(embeds.shape[1], device=embeds.device)[None, :]
                < lengths.to(embeds.device)[:, None]
            ).unsqueeze(-1)
            max_pool = out.masked_fill(~mask, -1e4).max(dim=1).values
            mean_pool = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
            return self.out(self.dropout(torch.cat([max_pool, mean_pool], dim=-1))).squeeze(-1)

        def forward(self, ids, lengths):
            return self.forward_embeds(self.embedding(ids), lengths)

    return BiLSTMClassifier()


def _batches(encoded: list[list[int]], labels, batch_size: int, shuffle: bool, rng):
    """Length-bucketed batches: sort within chunks of 50 batches, then shuffle batches."""
    order = np.arange(len(encoded))
    if shuffle:
        rng.shuffle(order)
    chunk = batch_size * 50
    batches = []
    for s in range(0, len(order), chunk):
        part = sorted(order[s : s + chunk], key=lambda i: len(encoded[i]))
        batches += [part[i : i + batch_size] for i in range(0, len(part), batch_size)]
    if shuffle:
        rng.shuffle(batches)
    for b in batches:
        yield b, (None if labels is None else np.asarray(labels)[b])


def _pad(seqs: list[list[int]]):
    torch = _torch()
    lengths = torch.tensor([len(s) for s in seqs], dtype=torch.long)
    ids = torch.zeros(len(seqs), int(lengths.max()), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return ids, lengths


class LSTMSentiment(SentimentModel):
    name = "bilstm"
    display_name = "BiLSTM"

    def __init__(self, net, vocab: Vocab, cfg: LSTMConfig, device=None, info=None):
        from .device import pick_device

        self.net = net
        self.vocab = vocab
        self.cfg = cfg
        self.device = device or pick_device()
        self.net.to(self.device).eval()
        self.info = info or {}

    @classmethod
    def fit(
        cls,
        train_texts,
        train_labels,
        val_texts,
        val_labels,
        cfg: LSTMConfig | None = None,
        epochs: int = 5,
        batch_size: int = 64,
        lr: float = 2e-3,
        weight_decay: float = 1e-5,
        patience: int = 2,
        device: str = "auto",
        seed: int = 13,
        verbose: bool = True,
    ) -> LSTMSentiment:
        torch = _torch()
        from .device import pick_device, seed_everything

        cfg = cfg or LSTMConfig()
        seed_everything(seed)
        dev = pick_device(device)
        vocab = Vocab.build(train_texts, max_size=cfg.vocab_size, min_freq=cfg.min_freq)
        net = build_network(cfg, len(vocab)).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
        steps_per_epoch = math.ceil(len(train_texts) / batch_size)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=lr, total_steps=max(1, epochs * steps_per_epoch), pct_start=0.1
        )
        loss_fn = torch.nn.BCEWithLogitsLoss()
        train_enc = [vocab.encode(t, cfg.max_len) for t in train_texts]
        rng = np.random.default_rng(seed)
        model = cls(net, vocab, cfg, dev)
        best_acc, best_state, bad, history = -1.0, None, 0, []
        start = time.perf_counter()
        for epoch in range(1, epochs + 1):
            net.train()
            total, n = 0.0, 0
            for idx, y in _batches(train_enc, train_labels, batch_size, True, rng):
                ids, lengths = _pad([train_enc[i] for i in idx])
                ids = ids.to(dev)
                target = torch.tensor(y, dtype=torch.float32, device=dev)
                logits = net(ids, lengths)
                loss = loss_fn(logits, target)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sched.step()
                total += float(loss.detach()) * len(idx)
                n += len(idx)
                if verbose and (n // batch_size) % 100 == 0:
                    print(
                        f"  epoch {epoch}: {n:,}/{len(train_enc):,} reviews, "
                        f"loss {total / n:.4f}, {time.perf_counter() - start:.0f}s",
                        flush=True,
                    )
            net.eval()
            val_acc = float((model.predict(val_texts) == np.asarray(val_labels)).mean())
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": round(total / n, 4),
                    "val_accuracy": round(val_acc, 4),
                }
            )
            if verbose:
                print(f"  epoch {epoch}: train loss {total / n:.4f}, val accuracy {val_acc:.4f}")
            if val_acc > best_acc:
                best_acc, bad = val_acc, 0
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        net.load_state_dict(best_state)
        net.eval()
        model.info = {
            "history": history,
            "best_val_accuracy": round(best_acc, 4),
            "device": str(dev),
            "train_seconds": round(time.perf_counter() - start, 1),
            "parameters": sum(p.numel() for p in net.parameters()),
        }
        return model

    def predict_proba(self, texts, batch_size: int = 256) -> np.ndarray:
        torch = _torch()
        texts = list(texts)
        enc = [self.vocab.encode(t, self.cfg.max_len) for t in texts]
        out = np.zeros(len(texts), dtype=np.float32)
        with torch.no_grad():
            for idx, _ in _batches(enc, None, batch_size, False, None):
                ids, lengths = _pad([enc[i] for i in idx])
                out[idx] = (
                    torch.sigmoid(self.net(ids.to(self.device), lengths)).float().cpu().numpy()
                )
        return out

    def gradient_attributions(self, text: str, steps: int = 32):
        """Integrated gradients on the embeddings, with an all-padding baseline."""
        torch = _torch()
        from .explain import integrated_gradients

        spans = token_spans(text)[: self.cfg.max_len]
        if not spans:
            return [], []
        ids = torch.tensor([[self.vocab.stoi.get(t, 1) for t, _, _ in spans]], device=self.device)
        lengths = torch.tensor([ids.shape[1]])
        with torch.no_grad():
            embeds = self.net.embedding(ids)
        scores = integrated_gradients(
            lambda e: self.net.forward_embeds(e, lengths.repeat(e.shape[0])),
            embeds,
            torch.zeros_like(embeds),
            steps,
        )
        return [(s, e) for _, s, e in spans], scores

    def save(self, directory: str | Path) -> Path:
        torch = _torch()
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        # Weights are stored as float16, which halves the file (the demo ships it) and
        # moves probabilities by well under 0.001. They load back as float32.
        state = {
            k: (v.half() if v.is_floating_point() else v) for k, v in self.net.state_dict().items()
        }
        torch.save(state, directory / "model.pt")
        self.vocab.save(directory / "vocab.json")
        (directory / "config.json").write_text(
            json.dumps({"config": asdict(self.cfg), "info": self.info}, indent=2), encoding="utf-8"
        )
        return directory

    @classmethod
    def load(cls, directory: str | Path, device: str = "auto") -> LSTMSentiment:
        torch = _torch()
        from .device import pick_device

        directory = Path(directory)
        meta = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        cfg = LSTMConfig(**meta["config"])
        vocab = Vocab.load(directory / "vocab.json")
        net = build_network(cfg, len(vocab))
        dev = pick_device(device)
        net.load_state_dict(torch.load(directory / "model.pt", map_location=dev, weights_only=True))
        return cls(net, vocab, cfg, dev, meta.get("info"))
