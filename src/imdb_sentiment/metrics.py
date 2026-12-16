"""Evaluation: accuracy with a bootstrap interval, precision/recall/F1, ROC AUC,
calibration error, confusion matrix, and a paired McNemar test between models."""

from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def bootstrap_ci(
    correct: np.ndarray, n_boot: int = 1000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean of a 0/1 vector."""
    rng = np.random.default_rng(seed)
    n = len(correct)
    means = np.concatenate(
        [  # in chunks, so 25k x 1000 never sits in memory at once
            correct[rng.integers(0, n, size=(min(100, n_boot - i), n))].mean(1)
            for i in range(0, n_boot, 100)
        ]
    )
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 15) -> float:
    """ECE over equal-width bins of the confidence in the predicted class."""
    pred = (p >= 0.5).astype(int)
    conf = np.where(pred == 1, p, 1 - p)
    correct = (pred == y).astype(float)
    edges = np.linspace(0.5, 1.0, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (conf > lo) & (conf <= hi) if lo > 0.5 else (conf >= lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def reliability_curve(y: np.ndarray, p: np.ndarray, bins: int = 10):
    edges = np.linspace(0, 1, bins + 1)
    mids, freq, counts = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (p >= lo) & (p < hi) if hi < 1 else (p >= lo) & (p <= hi)
        if m.any():
            mids.append(float(p[m].mean()))
            freq.append(float(y[m].mean()))
            counts.append(int(m.sum()))
    return {"mean_predicted": mids, "fraction_positive": freq, "count": counts}


def evaluate(y_true, prob_pos, threshold: float = 0.5) -> dict:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(prob_pos, dtype=float)
    pred = (p >= threshold).astype(int)
    lo, hi = bootstrap_ci((pred == y).astype(float))
    cm = confusion_matrix(y, pred, labels=[0, 1])
    return {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "accuracy_ci95": [lo, hi],
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)) if len(set(y)) == 2 else float("nan"),
        "ece": expected_calibration_error(y, p),
        "confusion_matrix": cm.tolist(),  # rows: true neg/pos, columns: predicted neg/pos
        "reliability": reliability_curve(y, p),
    }


def mcnemar(y_true, pred_a, pred_b) -> dict:
    """Exact-binomial McNemar test on the discordant pairs of two classifiers."""
    from scipy.stats import binomtest

    y = np.asarray(y_true)
    a_ok = np.asarray(pred_a) == y
    b_ok = np.asarray(pred_b) == y
    only_a = int((a_ok & ~b_ok).sum())
    only_b = int((~a_ok & b_ok).sum())
    n = only_a + only_b
    p = 1.0 if n == 0 else float(binomtest(only_a, n, 0.5).pvalue)
    return {"only_a_correct": only_a, "only_b_correct": only_b, "p_value": p}


def format_pct(x: float) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.2f}%"
