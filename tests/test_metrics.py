import numpy as np
import pytest

from imdb_sentiment.metrics import (
    bootstrap_ci,
    evaluate,
    expected_calibration_error,
    format_pct,
    mcnemar,
)


def test_evaluate_perfect_classifier():
    y = np.array([0, 1, 0, 1])
    m = evaluate(y, np.array([0.1, 0.9, 0.2, 0.8]))
    assert m["accuracy"] == 1.0 and m["f1"] == 1.0 and m["roc_auc"] == 1.0
    assert m["confusion_matrix"] == [[2, 0], [0, 2]]


def test_confusion_matrix_orientation():
    # rows are true labels, columns are predictions
    m = evaluate(np.array([1, 1, 0]), np.array([0.2, 0.9, 0.1]))
    assert m["confusion_matrix"] == [[1, 0], [1, 1]]
    assert m["recall"] == pytest.approx(0.5)


def test_bootstrap_interval_contains_mean():
    correct = (np.arange(1000) % 10 != 0).astype(float)  # 90% correct
    lo, hi = bootstrap_ci(correct, n_boot=300)
    assert lo < 0.9 < hi and hi - lo < 0.05


def test_ece_zero_when_calibrated_and_large_when_overconfident():
    y = np.array([1] * 80 + [0] * 20)
    assert expected_calibration_error(y, np.full(100, 0.8)) == pytest.approx(0.0, abs=1e-9)
    y2 = np.array([1] * 50 + [0] * 50)
    assert expected_calibration_error(y2, np.full(100, 0.99)) == pytest.approx(0.49, abs=1e-6)


def test_mcnemar_counts_discordant_pairs():
    y = np.array([1, 1, 1, 0, 0, 0])
    a = np.array([1, 1, 1, 0, 0, 1])
    b = np.array([0, 0, 1, 0, 0, 0])
    t = mcnemar(y, a, b)
    assert t["only_a_correct"] == 2 and t["only_b_correct"] == 1
    assert 0 < t["p_value"] <= 1
    assert mcnemar(y, a, a)["p_value"] == 1.0


def test_format_pct():
    assert format_pct(0.91234) == "91.23%"
    assert format_pct(float("nan")) == "n/a"
