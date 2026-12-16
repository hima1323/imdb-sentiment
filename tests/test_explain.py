import numpy as np
import pytest

from imdb_sentiment.base import SentimentModel
from imdb_sentiment.explain import explain, gradients_to_words, occlusion, to_html


class KeywordModel(SentimentModel):
    """p(positive) rises with 'good' and falls with 'bad'."""

    name = "kw"
    display_name = "Keyword"

    def predict_proba(self, texts):
        out = []
        for t in texts:
            words = t.lower().split()
            z = words.count("good") - words.count("bad")
            out.append(1 / (1 + np.exp(-z)))
        return np.asarray(out, dtype=np.float32)


def test_occlusion_signs_follow_the_model():
    exp = occlusion(KeywordModel(), "a good film with one bad scene and good music")
    scores = dict(zip([w for w, _ in exp.top(20)], [s for _, s in exp.top(20)], strict=True))
    assert scores["good"] > 0 and scores["bad"] < 0
    assert abs(scores.get("film", 0.0)) < 1e-6
    assert exp.method == "occlusion" and exp.probability > 0.5


def test_occlusion_spans_match_text():
    text = "good  bad\tgood"
    exp = occlusion(KeywordModel(), text)
    assert [text[s:e] for s, e in exp.words] == ["good", "bad", "good"]
    assert len(exp.as_records()) == 3


def test_occlusion_empty_text():
    exp = occlusion(KeywordModel(), "   ")
    assert exp.words == [] and exp.scores.shape == (0,)


def test_max_words_limits_work():
    exp = occlusion(KeywordModel(), " ".join(["good"] * 50), max_words=10)
    assert len(exp.words) == 10


def test_gradients_to_words_sums_sub_tokens():
    text = "unbelievably good"
    # word pieces "un", "##believ", "##ably", "good"
    spans = [(0, 2), (2, 8), (8, 12), (13, 17)]
    words, scores = gradients_to_words(text, spans, np.array([0.1, 0.2, 0.3, 1.0]))
    assert words == [(0, 12), (13, 17)]
    np.testing.assert_allclose(scores, [0.6, 1.0], rtol=1e-6)


def test_html_marks_both_directions_and_escapes():
    html = to_html(occlusion(KeywordModel(), "good <b> bad"))
    assert "towards positive" in html and "towards negative" in html
    assert "&lt;b&gt;" in html


def test_unknown_method():
    with pytest.raises(ValueError):
        explain(KeywordModel(), "good", method="magic")


def test_non_neural_model_has_no_gradients():
    assert not KeywordModel().supports_gradients
    with pytest.raises(NotImplementedError):
        explain(KeywordModel(), "good", method="ig")


def test_baseline_occlusion_on_real_model(baseline):
    exp = explain(baseline, "The acting was wonderful but the ending was awful")
    top = dict(exp.top(10))
    assert top["wonderful"] > 0 and top["awful"] < 0
