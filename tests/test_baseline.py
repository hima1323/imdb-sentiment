import numpy as np

from imdb_sentiment.baseline import TfidfLogReg
from imdb_sentiment.registry import available_models, detect_kind, load_model


def test_baseline_learns_toy_data(baseline, toy):
    acc = (baseline.predict(toy["test"].text) == toy["test"].label).mean()
    assert acc > 0.95
    assert baseline.info["C"] in (1.0, 4.0)
    assert set(baseline.info["val_accuracy_by_C"]) == {"1.0", "4.0"}


def test_probabilities_are_valid(baseline):
    p = baseline.predict_proba(["a wonderful superb film", "an awful boring waste"])
    assert p.shape == (2,) and p.dtype == np.float32
    assert p.min() >= 0 and p.max() <= 1
    assert p[0] > 0.5 > p[1]
    assert baseline.predict_proba([]).shape == (0,)


def test_top_features_have_the_right_sign(baseline):
    top = baseline.top_features(5)
    pos_words = " ".join(w for w, _ in top["positive"])
    assert all(c > 0 for _, c in top["positive"]) and all(c < 0 for _, c in top["negative"])
    assert any(w in pos_words for w in ("wonderful", "brilliant", "superb", "loved", "great"))


def test_save_load_round_trip(baseline, tmp_path):
    baseline.save(tmp_path / "tfidf-logreg")
    assert detect_kind(tmp_path / "tfidf-logreg") == "tfidf-logreg"
    loaded = load_model(tmp_path / "tfidf-logreg")
    texts = ["the plot was dull", "loved the music"]
    np.testing.assert_allclose(loaded.predict_proba(texts), baseline.predict_proba(texts))
    assert available_models(tmp_path) == {"tfidf-logreg": tmp_path / "tfidf-logreg"}


def test_pruned_vocabulary_is_not_saved(baseline):
    assert getattr(baseline.pipeline.named_steps["tfidf"], "stop_words_", None) is None


def test_fit_without_validation(toy):
    m = TfidfLogReg.fit(toy["train"].text, toy["train"].label, verbose=False)
    assert m.info["val_accuracy_by_C"] == {}
