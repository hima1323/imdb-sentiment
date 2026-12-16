"""LSTM and DistilBERT: training, inference, saving and gradients on tiny models (CPU)."""

import numpy as np
import pytest

from tests.conftest import HAS_TORCH, HAS_TRANSFORMERS

pytestmark = [pytest.mark.neural, pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")]


@pytest.fixture(scope="module")
def lstm(toy):
    from imdb_sentiment.lstm import LSTMConfig, LSTMSentiment

    cfg = LSTMConfig(vocab_size=500, embed_dim=16, hidden_dim=16, max_len=40, min_freq=1)
    return LSTMSentiment.fit(
        list(toy["train"].text),
        toy["train"].label.to_numpy(),
        list(toy["val"].text),
        toy["val"].label.to_numpy(),
        cfg=cfg,
        epochs=6,
        batch_size=32,
        lr=1e-2,
        device="cpu",
        verbose=False,
    )


def test_lstm_learns_toy_data(lstm, toy):
    acc = (lstm.predict(list(toy["test"].text)) == toy["test"].label.to_numpy()).mean()
    assert acc > 0.9
    assert lstm.info["history"][0]["epoch"] == 1
    assert lstm.info["parameters"] > 0


def test_lstm_predictions_keep_input_order(lstm):
    texts = ["superb wonderful moving", "awful dull worst", "superb wonderful moving film"]
    p = lstm.predict_proba(texts)
    assert p[0] > 0.5 > p[1] and p[2] > 0.5


def test_lstm_save_load(lstm, tmp_path):
    from imdb_sentiment.registry import load_model

    lstm.save(tmp_path / "bilstm")
    again = load_model(tmp_path / "bilstm", device="cpu")
    texts = ["the acting was great", "a boring waste"]
    np.testing.assert_allclose(again.predict_proba(texts), lstm.predict_proba(texts), atol=2e-3)


def test_lstm_integrated_gradients(lstm):
    from imdb_sentiment.explain import explain

    exp = explain(lstm, "The cast was superb but the ending was awful", method="ig")
    scores = dict(exp.top(20))
    assert scores["superb"] > 0 and scores["awful"] < 0
    assert lstm.supports_gradients


def test_ig_completeness(lstm):
    """Attributions sum to F(x) - F(baseline) (the completeness axiom), approximately."""
    import torch

    from imdb_sentiment.explain import integrated_gradients

    ids = torch.tensor([[lstm.vocab.stoi.get(w, 1) for w in ["superb", "film", "awful"]]])
    lengths = torch.tensor([3])
    with torch.no_grad():
        x = lstm.net.embedding(ids)
        f = lambda e: lstm.net.forward_embeds(e, lengths.repeat(e.shape[0]))  # noqa: E731
        gap = float(f(x) - f(torch.zeros_like(x)))
    scores = integrated_gradients(f, x, torch.zeros_like(x), steps=128)
    assert scores.sum() == pytest.approx(gap, rel=0.05, abs=1e-3)


def test_device_picker_falls_back_to_cpu():
    from imdb_sentiment.device import autocast_dtype, pick_device

    assert pick_device("cpu").type == "cpu"
    assert autocast_dtype(pick_device("cpu")) is None


def test_head_tail_truncation():
    from imdb_sentiment.transformer import head_tail_ids

    ids = list(range(100))
    out = head_tail_ids(ids, max_len=12, head=4, cls_id=-1, sep_id=-2)
    assert out == [-1, 0, 1, 2, 3, 94, 95, 96, 97, 98, 99, -2]
    assert head_tail_ids([5, 6], 12, 4, -1, -2) == [-1, 5, 6, -2]
    assert len(head_tail_ids(ids, 12, 50, -1, -2)) == 12


@pytest.mark.skipif(not HAS_TRANSFORMERS, reason="transformers not installed")
def test_distilbert_fine_tunes_and_round_trips(tiny_distilbert, toy, tmp_path):
    from imdb_sentiment.explain import explain
    from imdb_sentiment.registry import detect_kind, load_model
    from imdb_sentiment.transformer import DistilBertSentiment

    model, tok = tiny_distilbert
    m = DistilBertSentiment.fit(
        list(toy["train"].text),
        toy["train"].label.to_numpy(),
        list(toy["val"].text),
        toy["val"].label.to_numpy(),
        model=model,
        tokenizer=tok,
        epochs=4,
        batch_size=16,
        lr=3e-3,
        max_len=48,
        head=16,
        device="cpu",
        save_dir=tmp_path / "distilbert",
        verbose=False,
    )
    acc = (m.predict(list(toy["test"].text)) == toy["test"].label.to_numpy()).mean()
    assert acc > 0.85
    assert len(m.info["history"]) == 4

    assert detect_kind(tmp_path / "distilbert") == "distilbert"
    again = load_model(tmp_path / "distilbert", device="cpu")
    assert again.max_len == 48 and again.head == 16
    texts = ["superb moving film", "dull boring plot"]
    np.testing.assert_allclose(again.predict_proba(texts), m.predict_proba(texts), atol=1e-5)

    exp = explain(m, "The music was superb but the plot was awful", method="ig", steps=16)
    top = dict(exp.top(20))
    assert top["superb"] > top["awful"]
    occ = explain(m, "superb film", method="occlusion")
    assert len(occ.words) == 2
