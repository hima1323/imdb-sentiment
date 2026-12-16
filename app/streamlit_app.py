"""Review Lens: an interactive demo for the IMDB sentiment models.

Run locally with ``streamlit run app/streamlit_app.py``. The app uses every model it
finds under ``models/``. A fine-tuned DistilBERT can also come from the Hugging Face Hub:
set ``IMDB_DISTILBERT`` (an environment variable or a Streamlit secret) to its repo id.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import contextlib  # noqa: E402
import importlib  # noqa: E402

import imdb_sentiment.explain as explain_mod  # noqa: E402
import imdb_sentiment.registry as registry  # noqa: E402

# Streamlit Cloud can keep old modules loaded after a redeploy; reload them when possible.
for _mod in (explain_mod, registry):
    with contextlib.suppress(ImportError):
        importlib.reload(_mod)

MODELS_DIR = Path(os.environ.get("IMDB_MODELS_DIR", ROOT / "models"))
RESULTS_DIR = ROOT / "results"
POS_RGB, NEG_RGB = "37, 99, 235", "234, 88, 12"  # blue / orange: safe for colour blindness
SOURCE_NOTE = {
    "hf": "the official IMDB test split",
    "stanford": "the official IMDB test split",
    "csv": "a random half of the 50,000 reviews, not the official split; see the README",
}
LEDE_NAMES = {
    "tfidf-logreg": "a classic TF-IDF model",
    "bilstm": "a BiLSTM",
    "distilbert": "a fine-tuned DistilBERT",
}
SHORT = {"tfidf-logreg": "TF-IDF + LogReg", "bilstm": "BiLSTM", "distilbert": "DistilBERT"}
ABOUT = {
    "tfidf-logreg": "Word and word-pair counts, weighted by TF-IDF, fed to logistic "
    "regression. Fast and transparent; blind to word order beyond pairs.",
    "bilstm": "A bidirectional LSTM trained from scratch. It reads the review in order, "
    "so it can pick up some negation and contrast.",
    "distilbert": "A distilled BERT fine-tuned on IMDB. Pre-trained on a large corpus, so it "
    "knows a lot of language before it sees a single review.",
}

EXAMPLES = {
    "Mixed verdict": "The first hour drags and the dialogue is clumsy, but the final act is so "
    "moving that I left the cinema in tears. Flawed, yet I'd watch it again.",
    "Negation": "This is not a bad film at all. I was not bored for a single minute.",
    "Sarcasm": "Oh great, another two hours of my life I will never get back. Truly a "
    "masterpiece of tedium.",
    "Glowing": "A superb, beautifully shot film with a career-best performance at its heart. "
    "Funny, warm and wise.",
    "Damning": "Wooden acting, a plot full of holes and an ending that makes no sense. "
    "The worst film I have seen this year.",
}

st.set_page_config(page_title="Review Lens: IMDB sentiment", page_icon="🎬", layout="wide")

st.markdown(
    f"""
<style>
.block-container {{max-width: 1180px; padding-top: 2.2rem;}}
h1, h2, h3 {{letter-spacing: -0.01em;}}
.eyebrow {{font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.08em;
  opacity: 0.6; margin-bottom: 0.1rem;}}
.lede {{font-size: 1.02rem; opacity: 0.8; max-width: 760px; margin-top: -0.4rem;}}
.verdict {{border: 1px solid rgba(128,128,128,0.25); border-radius: 12px;
  padding: 1rem 1.2rem; height: 100%;}}
.verdict .label {{font-size: 1.6rem; font-weight: 650; line-height: 1.2;}}
.verdict .sub {{opacity: 0.7; font-size: 0.9rem;}}
.meter {{position: relative; height: 10px; border-radius: 5px; margin: 0.8rem 0 0.3rem;
  background: linear-gradient(90deg, rgba({NEG_RGB},0.85), rgba(160,160,160,0.35) 50%,
  rgba({POS_RGB},0.85));}}
.meter .pin {{position: absolute; top: -5px; width: 4px; height: 20px; border-radius: 2px;
  background: currentColor; transform: translateX(-2px);}}
.meter-scale {{display: flex; justify-content: space-between; font-size: 0.75rem;
  opacity: 0.65;}}
.review {{line-height: 2.0; font-size: 1.02rem; border: 1px solid rgba(128,128,128,0.25);
  border-radius: 12px; padding: 0.9rem 1.1rem;}}
.review .w {{border-radius: 4px; padding: 0.08rem 0.16rem;}}
.legend {{display: flex; gap: 1.2rem; align-items: center; font-size: 0.8rem; opacity: 0.8;
  margin: 0.4rem 0 0.2rem;}}
.legend span.sw {{display: inline-block; width: 14px; height: 14px; border-radius: 3px;
  vertical-align: -2px; margin-right: 0.35rem;}}
.card {{border: 1px solid rgba(128,128,128,0.25); border-radius: 12px; padding: 0.9rem 1rem;}}
.card .name {{font-weight: 600;}}
.card .big {{font-size: 1.35rem; font-weight: 650;}}
.muted {{opacity: 0.7; font-size: 0.88rem;}}
</style>
""",
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------- models
def _hub_distilbert_id() -> str | None:
    value = os.environ.get("IMDB_DISTILBERT")
    if value:
        return value
    try:
        return st.secrets.get("IMDB_DISTILBERT")  # type: ignore[no-any-return]
    except Exception:  # no secrets file
        return None


@st.cache_resource(show_spinner="Loading models ...")
def load_models() -> dict:
    models, problems = {}, {}
    for kind, path in registry.available_models(MODELS_DIR).items():
        try:
            models[kind] = registry.load_model(path, device="cpu")
        except Exception as exc:  # e.g. torch missing for the LSTM
            problems[kind] = f"{type(exc).__name__}: {exc}"
    hub_id = _hub_distilbert_id()
    if hub_id and "distilbert" not in models:
        try:
            from imdb_sentiment.transformer import DistilBertSentiment

            models["distilbert"] = DistilBertSentiment.load(hub_id, device="cpu")
        except Exception as exc:
            problems["distilbert"] = f"{type(exc).__name__}: {exc}"
    return {"models": models, "problems": problems}


@st.cache_data(show_spinner=False)
def load_metrics() -> dict:
    out = {}
    for kind in SHORT:
        f = RESULTS_DIR / kind / "metrics.json"
        if f.exists():
            out[kind] = json.loads(f.read_text(encoding="utf-8"))
    return out


# Leave-one-word-out costs one forward pass per word, which is slow for DistilBERT on a
# CPU, so long reviews are explained over their first words only.
OCCLUSION_WORDS = {"tfidf-logreg": 400, "bilstm": 400, "distilbert": 120}


def default_method(model) -> str:
    """Integrated gradients for neural models (cheaper), occlusion for the baseline."""
    return "ig" if model.supports_gradients else "occlusion"


@st.cache_data(show_spinner=False, max_entries=256)
def run_explanation(kind: str, text: str, method: str):
    model = load_models()["models"][kind]
    kw = {"max_words": OCCLUSION_WORDS.get(kind, 400)} if method == "occlusion" else {}
    exp = explain_mod.explain(model, text, method=method, **kw)
    return exp.probability, exp.words, exp.scores


def accuracy_note(kind: str) -> str:
    m = load_metrics().get(kind)
    return f" · {100 * m['metrics']['accuracy']:.1f}% test accuracy" if m else ""


# ----------------------------------------------------------------------------- views
def verdict_html(p: float, model_name: str) -> str:
    label = "Positive" if p >= 0.5 else "Negative"
    conf = p if p >= 0.5 else 1 - p
    strength = "clearly" if conf >= 0.9 else "fairly" if conf >= 0.7 else "narrowly"
    return f"""
<div class="verdict">
  <div class="eyebrow">{model_name}</div>
  <div class="label">{label}</div>
  <div class="sub">{strength} {label.lower()}: {100 * conf:.1f}% confident</div>
  <div class="meter" role="img" aria-label="Probability positive {100 * p:.0f} percent">
    <div class="pin" style="left: {100 * p:.1f}%"></div></div>
  <div class="meter-scale"><span>negative</span><span>p(positive) = {p:.2f}</span>
    <span>positive</span></div>
</div>"""


def legend_html(method: str) -> str:
    what = (
        "removing the word changes the score"
        if method == "occlusion"
        else "integrated-gradients attribution"
    )
    return f"""<div class="legend">
<span><span class="sw" style="background: rgba({POS_RGB},0.7)"></span>pushes towards positive</span>
<span><span class="sw" style="background: rgba({NEG_RGB},0.7)"></span>pushes towards negative</span>
<span>Shade = strength ({what}). Hover a word for its score.</span></div>"""


AXIS_TITLE = {
    "ig": "integrated-gradients score (log-odds units)",
    "occlusion": "drop in p(positive) when the word is removed",
}


def top_words_chart(text: str, words, scores, method: str = "occlusion", k: int = 12):
    import plotly.graph_objects as go

    if len(scores) == 0:
        return None
    order = np.argsort(-np.abs(scores))[:k][::-1]
    labels = [text[words[i][0] : words[i][1]].strip(".,!?;:\"'()") or "·" for i in order]
    vals = [float(scores[i]) for i in order]
    colours = [f"rgba({POS_RGB},0.85)" if v > 0 else f"rgba({NEG_RGB},0.85)" for v in vals]
    fig = go.Figure(
        go.Bar(
            x=vals,
            y=labels,
            orientation="h",
            marker_color=colours,
            hovertemplate="%{y}: %{x:+.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        height=34 * len(vals) + 60,
        margin=dict(l=8, r=8, t=8, b=30),
        xaxis_title=AXIS_TITLE.get(method, "score"),
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.add_vline(x=0, line_width=1, line_color="rgba(128,128,128,0.6)")
    fig.update_xaxes(zeroline=False, gridcolor="rgba(128,128,128,0.15)")
    return fig


def highlighted(text: str, words, scores, method: str) -> str:
    exp = explain_mod.Explanation(text, 0.0, list(words), np.asarray(scores), method)
    return f'<div class="review">{explain_mod.to_html(exp)}</div>'


def analyse_view(models: dict, text: str) -> None:
    kinds = list(models)
    left, right = st.columns([2, 1], gap="large")
    with right:
        kind = st.radio(
            "Model",
            kinds,
            index=len(kinds) - 1,
            format_func=lambda k: SHORT[k] + accuracy_note(k),
            horizontal=False,
            key="model_choice",
        )
        methods = ["ig", "occlusion"] if models[kind].supports_gradients else ["occlusion"]
        method = st.radio(
            "Explanation",
            methods,
            horizontal=True,
            key=f"method_{kind}",
            format_func={"occlusion": "Leave one word out", "ig": "Integrated gradients"}.get,
            help="Leave one word out: drop each word and see how far the score moves. Works "
            "for every model. Integrated gradients: follow the gradient from a blank input "
            "to the real one (neural models only).",
        )
        st.caption(ABOUT[kind])
    with st.spinner("Reading the review ..."):
        p, words, scores = run_explanation(kind, text, method)
    with left:
        st.markdown(verdict_html(p, models[kind].display_name), unsafe_allow_html=True)

    st.markdown("#### Why the model thinks so")
    st.markdown(legend_html(method), unsafe_allow_html=True)
    st.markdown(highlighted(text, words, scores, method), unsafe_allow_html=True)

    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        fig = top_words_chart(text, words, scores, method)
        if fig is not None:
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    with c2:
        if len(scores):
            i = int(np.argmax(np.abs(scores)))
            s, e = words[i]
            without = (text[:s] + text[e:]).strip()
            p2 = float(models[kind].predict_proba([without])[0])
            st.markdown("**What if we remove the strongest word?**")
            st.markdown(
                f"Without “{text[s:e]}”, p(positive) moves from **{p:.2f}** to **{p2:.2f}**."
            )
            if (p >= 0.5) != (p2 >= 0.5):
                st.markdown("That single word flips the verdict, so this prediction is fragile.")
            else:
                st.markdown("The verdict holds, so the model is leaning on more than one word.")
        table = pd.DataFrame(
            {
                "word": [text[a:b] for a, b in words],
                "score": np.round(np.asarray(scores, dtype=float), 4),
            }
        )
        with st.expander("All word scores"):
            st.dataframe(table, hide_index=True, width="stretch", height=260)
            st.download_button(
                "Download as CSV",
                table.to_csv(index=False).encode("utf-8"),
                file_name=f"explanation-{kind}-{method}.csv",
                mime="text/csv",
            )


def compare_view(models: dict, text: str) -> None:
    probs = {k: float(m.predict_proba([text])[0]) for k, m in models.items()}
    labels = {k: p >= 0.5 for k, p in probs.items()}
    if len(set(labels.values())) == 1:
        verdict = "positive" if next(iter(labels.values())) else "negative"
        who = "Both models agree" if len(models) == 2 else f"All {len(models)} models agree"
        st.success(f"{who}: **{verdict}**.")
    else:
        st.warning("The models disagree on this review. Mixed or sarcastic reviews often do this.")
    cols = st.columns(len(models), gap="medium")
    for col, (kind, p) in zip(cols, probs.items(), strict=True):
        with col:
            label = "Positive" if p >= 0.5 else "Negative"
            st.markdown(
                f"""<div class="card"><div class="name">{SHORT[kind]}</div>
<div class="big">{label}</div><div class="muted">p(positive) = {p:.3f}</div>
<div class="meter"><div class="pin" style="left:{100 * p:.1f}%"></div></div></div>""",
                unsafe_allow_html=True,
            )
    st.markdown("#### Word evidence, model by model")
    st.markdown(
        legend_html("occlusion").replace(
            "(removing the word changes the score)",
            "(each model is shaded on its own scale: leave-one-word-out for TF-IDF, integrated "
            "gradients for the neural models)",
        ),
        unsafe_allow_html=True,
    )
    for kind, model in models.items():
        method = default_method(model)
        _, words, scores = run_explanation(kind, text, method)
        st.markdown(f"**{SHORT[kind]}**")
        st.markdown(highlighted(text, words, scores, method), unsafe_allow_html=True)


def report_view(models: dict) -> None:
    metrics = load_metrics()
    if not metrics:
        st.info(
            "No evaluation results yet. Run `imdb-sentiment train ...` and `imdb-sentiment report`."
        )
        return
    any_m = next(iter(metrics.values()))
    data = any_m.get("data", {})
    st.markdown(
        f"Scores on **{data.get('test', {}).get('rows', 0):,}** held-out reviews "
        f"({SOURCE_NOTE.get(data.get('source'), 'source: ' + str(data.get('source')))}). "
        "Accuracy comes with a 95% bootstrap "
        "interval; ECE is the calibration error (lower is better)."
    )
    rows = []
    for kind, m in metrics.items():
        mm = m["metrics"]
        lo, hi = mm["accuracy_ci95"]
        rows.append(
            {
                "Model": SHORT[kind],
                "Accuracy": f"{100 * mm['accuracy']:.2f}%",
                "95% interval": f"{100 * lo:.1f} to {100 * hi:.1f}%",
                "F1": f"{mm['f1']:.4f}",
                "ROC AUC": f"{mm['roc_auc']:.4f}",
                "ECE": f"{mm['ece']:.4f}",
                "In this app": "yes" if kind in models else "no",
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    figs = RESULTS_DIR / "figures"
    shown = [
        f
        for f in ("confusion_matrices.png", "accuracy_by_length.png", "reliability.png")
        if (figs / f).exists()
    ]
    if shown:
        st.image(str(figs / shown[0]), width="stretch")
        if len(shown) > 1:
            cols = st.columns(len(shown) - 1)
            for col, f in zip(cols, shown[1:], strict=True):
                col.image(str(figs / f), width="stretch")
    report = RESULTS_DIR / "report.md"
    if report.exists():
        with st.expander("Full report: significance tests, hard slices, confident mistakes"):
            st.markdown(
                report.read_text(encoding="utf-8").replace("(figures/", "(results/figures/")
            )

    if "tfidf-logreg" in models:
        st.markdown("#### What the baseline learned")
        top = models["tfidf-logreg"].top_features(12)
        c1, c2 = st.columns(2)
        c1.markdown("**Most positive n-grams**")
        c1.dataframe(
            pd.DataFrame(top["positive"], columns=["n-gram", "weight"]).round(3),
            hide_index=True,
            width="stretch",
        )
        c2.markdown("**Most negative n-grams**")
        c2.dataframe(
            pd.DataFrame(top["negative"], columns=["n-gram", "weight"]).round(3),
            hide_index=True,
            width="stretch",
        )


# ----------------------------------------------------------------------------- page
def main() -> None:
    loaded = load_models()
    models, problems = loaded["models"], loaded["problems"]

    st.markdown('<div class="eyebrow">IMDB sentiment analysis</div>', unsafe_allow_html=True)
    st.title("Review Lens")
    names = [LEDE_NAMES[k] for k in models if k in LEDE_NAMES] or ["Each model"]
    who = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    st.markdown(
        f'<p class="lede">Paste a film review. {who[0].upper() + who[1:]} each give a verdict, '
        "and show which words moved them.</p>",
        unsafe_allow_html=True,
    )
    if not models:
        st.error(
            "No trained models found in `models/`. Train one with `imdb-sentiment train baseline`."
        )
        return
    for kind, msg in problems.items():
        st.caption(f"{SHORT.get(kind, kind)} could not be loaded here ({msg}).")

    if "review" not in st.session_state:
        st.session_state.review = EXAMPLES["Mixed verdict"]

    def use_example() -> None:
        choice = st.session_state.get("example")
        if choice:
            st.session_state.review = EXAMPLES[choice]

    st.pills("Try an example", list(EXAMPLES), key="example", on_change=use_example)
    text = st.text_area(
        "Review",
        key="review",
        height=130,
        max_chars=5000,
        label_visibility="collapsed",
        placeholder="Type or paste a review ...",
    )
    if not text.strip():
        st.info("Type a review above to see the verdict.")
        return

    view = (
        st.segmented_control(
            "View",
            ["Analyse", "Compare models", "How well they do"],
            default="Analyse",
            key="view",
            label_visibility="collapsed",
        )
        or "Analyse"
    )
    st.divider()
    if view == "Analyse":
        analyse_view(models, text)
    elif view == "Compare models":
        compare_view(models, text)
    else:
        report_view(models)

    st.divider()
    st.caption(
        "Built with scikit-learn, PyTorch and Hugging Face Transformers. Data: Large Movie "
        "Review Dataset (Maas et al., 2011). Scores describe the models, not the films."
    )


main()
