"""Error analysis: where each model fails, and where the models disagree."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

NEGATION = re.compile(r"\b(?:not|no|never|nothing|nobody|hardly|barely|\w+n't)\b", re.IGNORECASE)
CONTRAST = re.compile(r"\b(?:but|however|although|though|yet|despite)\b", re.IGNORECASE)
LENGTH_BINS = [0, 128, 256, 512, 1024, np.inf]
LENGTH_LABELS = ["< 128", "128-255", "256-511", "512-1023", "1024+"]


def slice_table(texts, y_true, preds: dict[str, np.ndarray]) -> pd.DataFrame:
    """Accuracy of every model on slices that are known to be hard for sentiment."""
    texts = pd.Series(list(texts))
    y = np.asarray(y_true)
    words = texts.str.split().str.len().to_numpy()
    n_neg = texts.str.count(NEGATION).to_numpy()
    slices = {"all reviews": np.ones(len(y), dtype=bool)}
    length_bin = pd.cut(words, LENGTH_BINS, labels=LENGTH_LABELS, right=False)
    for label in LENGTH_LABELS:
        slices[f"length {label} words"] = np.asarray(length_bin == label)
    slices["3+ negation words"] = n_neg >= 3
    slices["contrast word (but, however...)"] = texts.str.contains(CONTRAST).to_numpy()
    slices["exclamation mark"] = texts.str.contains("!", regex=False).to_numpy()
    rows = []
    for name, m in slices.items():
        if not m.any():
            continue
        row = {"slice": name, "reviews": int(m.sum())}
        for model, p in preds.items():
            row[model] = float((np.asarray(p)[m] == y[m]).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def confident_mistakes(texts, y_true, prob_pos, k: int = 10, max_chars: int = 400) -> pd.DataFrame:
    """The ``k`` wrong predictions the model was most sure about."""
    y = np.asarray(y_true)
    p = np.asarray(prob_pos)
    pred = (p >= 0.5).astype(int)
    conf = np.where(pred == 1, p, 1 - p)
    wrong = np.flatnonzero(pred != y)
    top = wrong[np.argsort(-conf[wrong])][:k]
    texts = list(texts)
    return pd.DataFrame(
        {
            "true": ["positive" if y[i] else "negative" for i in top],
            "confidence": [round(float(conf[i]), 4) for i in top],
            "review": [
                texts[i][:max_chars] + ("..." if len(texts[i]) > max_chars else "") for i in top
            ],
        }
    )


def agreement_table(y_true, preds: dict[str, np.ndarray]) -> pd.DataFrame:
    """How often each pair of models is right/wrong together."""
    y = np.asarray(y_true)
    names = list(preds)
    rows = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            ok_a, ok_b = preds[a] == y, preds[b] == y
            rows.append(
                {
                    "model A": a,
                    "model B": b,
                    "both right": float((ok_a & ok_b).mean()),
                    "only A right": float((ok_a & ~ok_b).mean()),
                    "only B right": float((~ok_a & ok_b).mean()),
                    "both wrong": float((~ok_a & ~ok_b).mean()),
                }
            )
    if len(names) > 1:
        all_wrong = np.all([preds[n] != y for n in names], axis=0)
        rows.append(
            {
                "model A": "all models",
                "model B": "",
                "both right": float("nan"),
                "only A right": float("nan"),
                "only B right": float("nan"),
                "both wrong": float(all_wrong.mean()),
            }
        )
    return pd.DataFrame(rows)
