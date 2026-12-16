"""Loading and cleaning the IMDB Large Movie Review Dataset (Maas et al., 2011).

Three sources are supported, all returning the same columns (``text``, ``label``):

* ``hf``       - the official 25k/25k split from the Hugging Face Hub (``stanfordnlp/imdb``).
* ``stanford`` - the original ``aclImdb_v1.tar.gz`` archive, downloaded and cached.
* ``csv``      - any CSV with a review column and a positive/negative column, such as the
  "IMDB Dataset of 50K Movie Reviews" file on Kaggle. It has no official split, so a
  seeded, stratified 50/50 split is made instead.

Labels are always ``1`` for positive and ``0`` for negative.
"""

from __future__ import annotations

import html
import re
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

STANFORD_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
LABEL_NAMES = ("negative", "positive")

_BR = re.compile(r"<br\s*/?>", flags=re.IGNORECASE)
_TAG = re.compile(r"<[^>]+>")
_SPACES = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Remove HTML line breaks and tags, unescape entities and collapse whitespace.

    Case and punctuation are kept: DistilBERT is uncased internally, and the other
    models lowercase in their own tokenisers. Exclamation marks carry sentiment.
    """
    text = _BR.sub(" ", str(text))
    text = _TAG.sub(" ", text)
    text = html.unescape(text)
    return _SPACES.sub(" ", text).strip()


@dataclass
class Splits:
    """Train, validation and test frames, each with ``text`` and ``label`` columns."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    source: str

    def summary(self) -> dict[str, object]:
        return {
            "source": self.source,
            **{
                name: {"rows": len(df), "positive_share": round(float(df["label"].mean()), 4)}
                for name, df in (("train", self.train), ("val", self.val), ("test", self.test))
            },
        }


def _finalise(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({"text": df["text"].map(clean_text), "label": df["label"].astype(int)})
    return out.reset_index(drop=True)


def stratified_split(
    df: pd.DataFrame, fraction: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split ``df`` into (rest, held_out) with ``fraction`` of each class held out."""
    if not 0 < fraction < 1:
        raise ValueError("fraction must be between 0 and 1")
    rng = np.random.default_rng(seed)
    held = []
    for _, group in df.groupby("label"):
        idx = group.index.to_numpy().copy()
        rng.shuffle(idx)
        held.append(idx[: round(len(idx) * fraction)])
    held_idx = np.sort(np.concatenate(held))
    mask = df.index.isin(held_idx)
    return df[~mask].reset_index(drop=True), df[mask].reset_index(drop=True)


def _label_from_csv(value: object) -> int:
    s = str(value).strip().lower()
    if s in {"positive", "pos", "1", "1.0"}:
        return 1
    if s in {"negative", "neg", "0", "0.0"}:
        return 0
    raise ValueError(f"unrecognised sentiment label: {value!r}")


def load_csv(
    path: str | Path, text_col: str = "review", label_col: str = "sentiment", seed: int = 13
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load a 50k-style CSV and make a stratified 50/50 train/test split."""
    raw = pd.read_csv(path)
    missing = {text_col, label_col} - set(raw.columns)
    if missing:
        raise ValueError(f"{path} is missing columns {sorted(missing)}; found {list(raw.columns)}")
    df = pd.DataFrame({"text": raw[text_col], "label": raw[label_col].map(_label_from_csv)})
    df = df.drop_duplicates("text").reset_index(drop=True)
    train, test = stratified_split(df, 0.5, seed)
    return _finalise(train), _finalise(test)


def load_hf() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Official split from the Hugging Face Hub (needs the ``datasets`` package)."""
    from datasets import load_dataset  # imported lazily: optional dependency

    ds = load_dataset("stanfordnlp/imdb")
    return _finalise(ds["train"].to_pandas()), _finalise(ds["test"].to_pandas())


def _read_stanford_split(root: Path, split: str) -> pd.DataFrame:
    rows = []
    for label_name, label in (("pos", 1), ("neg", 0)):
        for f in sorted((root / split / label_name).glob("*.txt")):
            rows.append((f.read_text(encoding="utf-8"), label))
    return pd.DataFrame(rows, columns=["text", "label"])


def load_stanford(cache_dir: str | Path = "data") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download (once) and read the original aclImdb archive."""
    cache = Path(cache_dir)
    root = cache / "aclImdb"
    if not root.exists():
        cache.mkdir(parents=True, exist_ok=True)
        archive = cache / "aclImdb_v1.tar.gz"
        if not archive.exists():
            print(f"Downloading {STANFORD_URL} (about 80 MB) ...")
            urllib.request.urlretrieve(STANFORD_URL, archive)
        with tarfile.open(archive) as tar:
            try:
                tar.extractall(cache, filter="data")  # Python 3.12+: refuse unsafe paths
            except TypeError:  # older Python without extraction filters
                tar.extractall(cache)
    return _finalise(_read_stanford_split(root, "train")), _finalise(
        _read_stanford_split(root, "test")
    )


def load_splits(
    source: str = "hf",
    csv_path: str | Path | None = None,
    val_fraction: float = 0.1,
    limit: int | None = None,
    seed: int = 13,
    cache_dir: str | Path = "data",
) -> Splits:
    """Load IMDB and carve a stratified validation set out of the training data.

    ``limit`` keeps a stratified sample of at most ``limit`` rows per split, which is
    handy for smoke runs on a CPU.
    """
    if source == "hf":
        train, test = load_hf()
    elif source == "stanford":
        train, test = load_stanford(cache_dir)
    elif source == "csv":
        if csv_path is None:
            raise ValueError("source='csv' needs csv_path")
        train, test = load_csv(csv_path, seed=seed)
    else:
        raise ValueError(f"unknown source {source!r}; use hf, stanford or csv")

    train, val = stratified_split(train, val_fraction, seed)
    if limit is not None:
        train, val, test = (_sample(df, limit, seed) for df in (train, val, test))
    return Splits(train=train, val=val, test=test, source=source)


def _sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if len(df) <= n:
        return df
    _, sample = stratified_split(df, n / len(df), seed)
    return sample
