import pandas as pd
import pytest

from imdb_sentiment.data import clean_text, load_csv, load_splits, stratified_split


def test_clean_text_removes_html_and_unescapes():
    raw = "Great film!<br /><br />The <i>best</i> &amp; boldest.   Really"
    assert clean_text(raw) == "Great film! The best & boldest. Really"


def test_clean_text_keeps_case_and_apostrophes():
    assert clean_text("I didn't LOVE it") == "I didn't LOVE it"


def test_stratified_split_keeps_class_balance():
    df = pd.DataFrame({"text": [f"t{i}" for i in range(100)], "label": [0] * 60 + [1] * 40})
    rest, held = stratified_split(df, 0.25, seed=1)
    assert len(rest) + len(held) == 100
    assert held["label"].sum() == 10 and (held["label"] == 0).sum() == 15
    assert set(rest.text).isdisjoint(held.text)


def test_stratified_split_is_seeded():
    df = pd.DataFrame({"text": [f"t{i}" for i in range(50)], "label": [0, 1] * 25})
    assert stratified_split(df, 0.2, 7)[1].equals(stratified_split(df, 0.2, 7)[1])


def test_stratified_split_rejects_bad_fraction():
    with pytest.raises(ValueError):
        stratified_split(pd.DataFrame({"text": ["a"], "label": [1]}), 1.0, 0)


def _csv(tmp_path):
    rows = [(f"Review number {i} <br />", "positive" if i % 2 else "negative") for i in range(40)]
    rows.append(("Review number 1 <br />", "positive"))  # duplicate, should be dropped
    path = tmp_path / "imdb.csv"
    pd.DataFrame(rows, columns=["review", "sentiment"]).to_csv(path, index=False)
    return path


def test_load_csv_split_and_labels(tmp_path):
    train, test = load_csv(_csv(tmp_path))
    assert len(train) == len(test) == 20
    assert set(train.label) == {0, 1}
    assert not train.text.str.contains("<br").any()
    assert set(train.text).isdisjoint(test.text)


def test_load_csv_reports_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"x": [1]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing columns"):
        load_csv(path)


def test_load_splits_csv_with_validation_and_limit(tmp_path):
    s = load_splits("csv", csv_path=_csv(tmp_path), val_fraction=0.2, limit=10)
    assert len(s.val) == 4 and len(s.train) == 10 and len(s.test) == 10
    summary = s.summary()
    assert summary["source"] == "csv" and summary["test"]["rows"] == 10


def test_load_splits_unknown_source():
    with pytest.raises(ValueError):
        load_splits("nowhere")
