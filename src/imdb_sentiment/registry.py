"""Find and load saved models by directory."""

from __future__ import annotations

from pathlib import Path

from .base import SentimentModel

KINDS = ("tfidf-logreg", "bilstm", "distilbert")


def detect_kind(directory: str | Path) -> str:
    d = Path(directory)
    if (d / "model.joblib").exists():
        return "tfidf-logreg"
    if (d / "vocab.json").exists() and (d / "model.pt").exists():
        return "bilstm"
    if (d / "config.json").exists() and (d / "imdb_sentiment.json").exists():
        return "distilbert"
    raise FileNotFoundError(f"no saved model found in {d}")


def load_model(directory: str | Path, device: str = "auto") -> SentimentModel:
    kind = detect_kind(directory)
    if kind == "tfidf-logreg":
        from .baseline import TfidfLogReg

        return TfidfLogReg.load(directory)
    if kind == "bilstm":
        from .lstm import LSTMSentiment

        return LSTMSentiment.load(directory, device=device)
    from .transformer import DistilBertSentiment

    return DistilBertSentiment.load(directory, device=device)


def available_models(root: str | Path = "models") -> dict[str, Path]:
    """Saved models under ``root``, in a fixed order (baseline, LSTM, DistilBERT)."""
    root = Path(root)
    found: dict[str, Path] = {}
    if not root.exists():
        return found
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        try:
            found[detect_kind(d)] = d
        except FileNotFoundError:
            continue
    return {k: found[k] for k in KINDS if k in found}
