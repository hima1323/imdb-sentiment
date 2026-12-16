"""Smoke tests for the Streamlit app, run headless with Streamlit's AppTest."""

import importlib.util
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("streamlit") is None, reason="streamlit not installed"
)

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


@pytest.fixture
def app(baseline, tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    baseline.save(tmp_path / "tfidf-logreg")
    monkeypatch.setenv("IMDB_MODELS_DIR", str(tmp_path))
    monkeypatch.delenv("IMDB_DISTILBERT", raising=False)
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def _html(at) -> str:
    return "\n".join(m.value for m in at.markdown)


def test_app_renders_verdict_and_highlights(app):
    html = _html(app)
    assert "Review Lens" in [t.value for t in app.title]
    assert 'class="verdict"' in html and 'class="review"' in html
    assert "pushes towards positive" in html


def test_app_new_review_updates_verdict(app):
    app.text_area(key="review").set_value("Superb, wonderful, brilliant. I loved it.").run()
    assert not app.exception
    assert "Positive" in _html(app)
    app.text_area(key="review").set_value("Awful, boring, the worst waste of time.").run()
    assert "Negative" in _html(app)


def test_app_compare_and_report_views(app):
    app.segmented_control(key="view").set_value("Compare models").run()
    assert not app.exception
    assert "All 1 models agree" in "\n".join(s.value for s in app.success)
    app.segmented_control(key="view").set_value("How well they do").run()
    assert not app.exception


def test_app_empty_review(app):
    app.text_area(key="review").set_value("   ").run()
    assert not app.exception
    assert any("Type a review" in i.value for i in app.info)


def test_app_example_pills(app):
    app.pills(key="example").set_value("Negation").run()
    assert not app.exception
    assert app.text_area(key="review").value.startswith("This is not a bad film")
