"""Command line: train, evaluate, report, predict and explain.

Examples::

    imdb-sentiment train baseline
    imdb-sentiment train lstm --epochs 6
    imdb-sentiment train distilbert --epochs 2 --batch-size 16
    imdb-sentiment report
    imdb-sentiment predict "A slow start, but the last hour is wonderful."
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _data_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--source",
        choices=["hf", "stanford", "csv"],
        default="hf",
        help="hf = official split from the Hugging Face Hub (default); stanford = "
        "original archive; csv = a 50k Kaggle-style CSV split 50/50",
    )
    p.add_argument("--csv", type=Path, help="path to the CSV when --source csv")
    p.add_argument("--limit", type=int, help="stratified sample per split, for smoke runs")
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--models-dir", type=Path, default=Path("models"))
    p.add_argument("--results-dir", type=Path, default=Path("results"))


def _load(args):
    from .data import load_splits

    splits = load_splits(
        args.source, csv_path=args.csv, limit=args.limit, seed=args.seed, cache_dir=args.data_dir
    )
    s = splits.summary()
    print(
        f"Data ({s['source']}): train {s['train']['rows']:,}, val {s['val']['rows']:,}, "
        f"test {s['test']['rows']:,}"
    )
    return splits


def cmd_train(args) -> int:
    from .metrics import format_pct
    from .report import save_predictions

    if args.threads:
        import torch

        torch.set_num_threads(args.threads)
    splits = _load(args)
    tr, va, te = splits.train, splits.val, splits.test
    if args.model == "baseline":
        from .baseline import TfidfLogReg

        model = TfidfLogReg.fit(tr.text, tr.label, va.text, va.label)
    elif args.model == "lstm":
        from .lstm import LSTMConfig, LSTMSentiment

        cfg = LSTMConfig(max_len=args.max_len or 400, hidden_dim=args.hidden, embed_dim=args.embed)
        model = LSTMSentiment.fit(
            list(tr.text),
            tr.label.to_numpy(),
            list(va.text),
            va.label.to_numpy(),
            cfg=cfg,
            epochs=args.epochs or 6,
            batch_size=args.batch_size or 64,
            lr=args.lr or 2e-3,
            device=args.device,
            seed=args.seed,
        )
    else:
        from .transformer import DistilBertSentiment

        model = DistilBertSentiment.fit(
            list(tr.text),
            tr.label.to_numpy(),
            list(va.text),
            va.label.to_numpy(),
            checkpoint=args.checkpoint,
            epochs=args.epochs or 2,
            batch_size=args.batch_size or 16,
            grad_accum=args.grad_accum,
            lr=args.lr or 2e-5,
            max_len=args.max_len or 512,
            head=args.head,
            device=args.device,
            seed=args.seed,
            save_dir=args.models_dir / "distilbert",
        )
    out_dir = args.models_dir / model.name
    model.save(out_dir)
    probs = model.predict_proba(list(te.text))
    res = save_predictions(
        args.results_dir, model.name, te.text, te.label, probs, model.info, splits.summary()
    )
    acc = float(((probs >= 0.5).astype(int) == te.label.to_numpy()).mean())
    print(f"Saved model to {out_dir}; test accuracy {format_pct(acc)}; metrics in {res}")
    return 0


def cmd_report(args) -> int:
    from .report import build_report

    texts = None if args.no_texts else list(_load(args).test.text)
    out = build_report(args.results_dir, texts=texts, figures=not args.no_figures)
    print(f"Wrote {out}")
    return 0


def _model(args):
    from .registry import available_models, load_model

    if args.model_dir:
        return load_model(args.model_dir, device=args.device)
    found = available_models(args.models_dir)
    if not found:
        sys.exit(f"No saved models in {args.models_dir}. Train one first.")
    return load_model(list(found.values())[-1], device=args.device)


def cmd_predict(args) -> int:
    model = _model(args)
    texts = args.text or [line.strip() for line in sys.stdin if line.strip()]
    for t, p in zip(texts, model.predict_proba(texts), strict=True):
        label = "positive" if p >= 0.5 else "negative"
        print(
            json.dumps(
                {
                    "model": model.name,
                    "label": label,
                    "p_positive": round(float(p), 4),
                    "text": t[:80],
                }
            )
        )
    return 0


def cmd_explain(args) -> int:
    from .explain import explain

    model = _model(args)
    exp = explain(model, args.text, method=args.method)
    print(f"{model.display_name}: p(positive) = {exp.probability:.3f} ({exp.method})")
    for word, score in exp.top(args.top):
        print(f"  {score:+.4f}  {word}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="imdb-sentiment", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="train a model, then evaluate it on the test set")
    t.add_argument("model", choices=["baseline", "lstm", "distilbert"])
    _data_args(t)
    t.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    t.add_argument("--threads", type=int, help="CPU threads for torch (CPU runs only)")
    t.add_argument("--epochs", type=int)
    t.add_argument("--batch-size", type=int)
    t.add_argument("--lr", type=float)
    t.add_argument("--max-len", type=int, help="tokens kept per review")
    t.add_argument("--grad-accum", type=int, default=1, help="DistilBERT: accumulation steps")
    t.add_argument("--head", type=int, default=128, help="DistilBERT: head tokens kept")
    t.add_argument("--checkpoint", default="distilbert-base-uncased")
    t.add_argument("--hidden", type=int, default=128, help="LSTM hidden size")
    t.add_argument("--embed", type=int, default=200, help="LSTM embedding size")
    t.set_defaults(func=cmd_train)

    r = sub.add_parser("report", help="compare every trained model on the test set")
    _data_args(r)
    r.add_argument("--no-texts", action="store_true", help="skip slices (no data download)")
    r.add_argument("--no-figures", action="store_true")
    r.set_defaults(func=cmd_report)

    for name, fn in (("predict", cmd_predict), ("explain", cmd_explain)):
        p = sub.add_parser(name, help=f"{name} with a saved model")
        p.add_argument("text", nargs="*" if name == "predict" else None)
        p.add_argument("--model-dir", type=Path, help="defaults to the strongest saved model")
        p.add_argument("--models-dir", type=Path, default=Path("models"))
        p.add_argument("--device", default="auto")
        if name == "explain":
            p.add_argument("--method", choices=["occlusion", "ig"], default="occlusion")
            p.add_argument("--top", type=int, default=10)
        p.set_defaults(func=fn)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
