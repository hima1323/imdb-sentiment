"""Shared fixtures: a small synthetic review corpus that every model can learn quickly."""

from __future__ import annotations

import importlib.util

import numpy as np
import pandas as pd
import pytest

POS = ["wonderful", "brilliant", "superb", "moving", "excellent", "loved", "beautiful", "great"]
NEG = ["awful", "boring", "terrible", "dull", "waste", "worst", "bad", "hated"]
FILLER = [
    "the",
    "film",
    "plot",
    "acting",
    "was",
    "and",
    "story",
    "movie",
    "it",
    "director",
    "cast",
    "really",
    "quite",
    "scenes",
    "ending",
    "music",
]

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_TRANSFORMERS = HAS_TORCH and importlib.util.find_spec("transformers") is not None


def make_reviews(n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        label = i % 2
        cue = POS if label else NEG
        words = list(rng.choice(FILLER, size=rng.integers(8, 20)))
        for _ in range(rng.integers(2, 4)):
            words.insert(int(rng.integers(0, len(words) + 1)), str(rng.choice(cue)))
        text = " ".join(words).capitalize() + (" !" if rng.random() < 0.3 else ".")
        rows.append((text + "<br /><br />" if i % 7 == 0 else text, label))
    return pd.DataFrame(rows, columns=["text", "label"])


@pytest.fixture(scope="session")
def toy():
    from imdb_sentiment.data import _finalise

    return {
        "train": _finalise(make_reviews(400, 1)),
        "val": _finalise(make_reviews(80, 2)),
        "test": _finalise(make_reviews(120, 3)),
    }


@pytest.fixture(scope="session")
def baseline(toy):
    from imdb_sentiment.baseline import TfidfLogReg

    return TfidfLogReg.fit(
        toy["train"].text,
        toy["train"].label,
        toy["val"].text,
        toy["val"].label,
        c_grid=(1.0, 4.0),
        verbose=False,
    )


@pytest.fixture(scope="session")
def tiny_distilbert(tmp_path_factory):
    """A 1-layer randomly initialised DistilBERT with a word-level vocab (no download)."""
    if not HAS_TRANSFORMERS:
        pytest.skip("transformers not installed")
    from transformers import (
        DistilBertConfig,
        DistilBertForSequenceClassification,
        DistilBertTokenizerFast,
    )

    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "!", ".", *POS, *NEG, *FILLER, "##s"]
    # transformers >= 5 builds the tokenizer from a vocab dict; 4.x reads a vocab file.
    tok = DistilBertTokenizerFast(vocab={w: i for i, w in enumerate(vocab)}, do_lower_case=True)
    if tok.tokenize("superb")[0] == "[UNK]":
        path = tmp_path_factory.mktemp("tok") / "vocab.txt"
        path.write_text("\n".join(vocab), encoding="utf-8")
        tok = DistilBertTokenizerFast(vocab_file=str(path), do_lower_case=True)
    assert tok.tokenize("superb") == ["superb"]
    cfg = DistilBertConfig(
        vocab_size=len(vocab),
        dim=32,
        n_layers=1,
        n_heads=2,
        hidden_dim=64,
        max_position_embeddings=64,
        num_labels=2,
        dropout=0.0,
        attention_dropout=0.0,
        seq_classif_dropout=0.0,
    )
    import torch

    torch.manual_seed(0)
    return DistilBertForSequenceClassification(cfg), tok
