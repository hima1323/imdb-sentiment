# IMDB sentiment analysis: from TF-IDF to DistilBERT

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://imdb-review-lens.streamlit.app)
[![CI](https://github.com/hima1323/imdb-sentiment/actions/workflows/ci.yml/badge.svg)](https://github.com/hima1323/imdb-sentiment/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Three generations of NLP on one classic task, the
[Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/) (Maas et al., 2011):
25,000 training and 25,000 test reviews, each labelled positive or negative.

| | Model | Idea |
|---|---|---|
| 1 | **TF-IDF + logistic regression** | Word and word-pair counts, a linear classifier. Seconds to train. |
| 2 | **BiLSTM** | Learned word embeddings read in both directions, trained from scratch. |
| 3 | **DistilBERT, fine-tuned** | A pre-trained transformer (Sanh et al., 2019), adapted to reviews. |

The project compares them properly (bootstrap intervals, McNemar tests, calibration, error
slices), explains every prediction word by word, and ships a demo app, **Review Lens**.

**Live demo: [imdb-review-lens.streamlit.app](https://imdb-review-lens.streamlit.app)** (runs the baseline and the BiLSTM; the app sleeps when idle, so the first visit takes a minute to wake it).

![Review Lens shading each word of a mixed review by how much it pushed the BiLSTM towards positive or negative](results/figures/app_explanation.png)

*A mixed review in Review Lens: "drags" and "clumsy" pull towards negative, "but", "moving" and "yet" pull back, and the BiLSTM lands on positive (p = 0.90).*

## Results

Measured in this repository on a CPU (the numbers in `results/`), on 24,791 held-out reviews:

| Model | Test accuracy (95% CI) | F1 | ROC AUC | Calibration error | Training |
|---|---|---|---|---|---|
| TF-IDF + logistic regression | **91.3%** (91.0 to 91.6) | 0.914 | 0.971 | 0.027 | 1 min, CPU |
| BiLSTM (4 epochs) | **89.3%** (88.9 to 89.7) | 0.894 | 0.959 | 0.057 | 35 min, CPU |
| DistilBERT (2 epochs) | train it on a GPU, see below | | | | under an hour, laptop GPU |

The two models disagree on 7.4% of reviews, and the baseline is right more often when they
do (McNemar p < 1e-30). The BiLSTM reads only the first 400 tokens, so it falls to 86% on
reviews of 512+ words, where the bag of words is unaffected. The full write-up, with
hard slices, confident mistakes and figures, is in [`results/report.md`](results/report.md).

> **How these were measured.** The machine that built this repository could not reach the
> Hugging Face Hub or the Stanford site, so these runs used a public copy of the same 50,000
> reviews, de-duplicated and split at random 50/50 (`--source csv`). A random split can put
> reviews of the same film on both sides, so expect scores about 1 to 2 points lower on the
> official split, which the default `--source hf` uses. Re-running the commands below on the
> official split refreshes every number and figure.

![Accuracy by review length](results/figures/accuracy_by_length.png)

## What is in the box

- **One interface for three models.** Every model is a `SentimentModel` with
  `predict_proba`, so evaluation, explanations and the app treat them the same way.
- **Long reviews, handled.** About 13% of IMDB reviews are longer than DistilBERT's 512
  tokens. Following Sun et al. (2019), long reviews keep their first 128 and last 382 tokens,
  because the verdict usually sits at the start or the end.
- **Fair evaluation.** Accuracy with a 95% bootstrap interval, precision, recall, F1, ROC AUC,
  expected calibration error, confusion matrices, a paired exact McNemar test between every
  pair of models, accuracy on hard slices (long reviews, heavy negation, contrast words) and
  the most confident mistakes.
- **Explainability.** *Leave one word out* (occlusion, works for every model) and
  *integrated gradients* (Sundararajan et al., 2017) for the neural models, both mapped back
  onto the words of the original review. The tests check the completeness axiom of
  integrated gradients (attributions sum to the change in the logit).
- **Runs anywhere.** CUDA (with bf16 or fp16 mixed precision), Apple Silicon (MPS) or CPU,
  picked automatically.
- **Tested.** 40+ tests, including tiny end-to-end training runs for the LSTM and DistilBERT
  that need no downloads, and headless tests of the Streamlit app. CI runs on Python
  3.11 to 3.13, plus a job without PyTorch to keep the core light.

## Quick start

```bash
git clone https://github.com/hima1323/imdb-sentiment.git
cd imdb-sentiment
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
```

Install PyTorch for your machine first (pick the right command at
[pytorch.org](https://pytorch.org/get-started/locally/)), for example on an NVIDIA GPU:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

Then the project with everything:

```bash
pip install -e ".[all]"
```

Try the bundled models straight away:

```bash
streamlit run app/streamlit_app.py
imdb-sentiment predict "A slow start, but the last hour is wonderful."
imdb-sentiment explain "Not a bad film at all, I was never bored." --method ig
```

## Reproduce the results

Each `train` command downloads the official split from the Hugging Face Hub (or use
`--source stanford` for the original archive), trains, then evaluates on the 25,000 test
reviews and saves `results/<model>/metrics.json`.

```bash
imdb-sentiment train baseline                 # about 1 minute on a laptop CPU
imdb-sentiment train lstm --epochs 6          # a few minutes per epoch on a GPU
imdb-sentiment train distilbert --epochs 2    # the main GPU job
imdb-sentiment report                         # results/report.md and results/figures/
```

**DistilBERT on a laptop GPU.** The defaults (batch 16, 512 tokens, mixed precision) need
roughly 8 to 10 GB of GPU memory. On a 6 to 8 GB card keep the effective batch of 16 with
gradient accumulation:

```bash
imdb-sentiment train distilbert --epochs 2 --batch-size 8 --grad-accum 2
```

If memory is still short, `--max-len 384` trades a little accuracy for speed. On a Mac,
the same command runs on MPS without mixed precision. Use `--limit 2000` on any command for
a quick smoke run.

**Expected test accuracy on the official split**, from the literature and from the setup
used here:

| Model | Expected accuracy | Reference |
|---|---|---|
| TF-IDF (1-2 grams) + logistic regression | about 89 to 90% | bag-of-n-grams baselines, Wang and Manning (2012) |
| BiLSTM from scratch | about 87 to 89% | typical for randomly initialised embeddings |
| DistilBERT, fine-tuned | about 92.8 to 93.5% | 92.82% in Sanh et al. (2019), Table 2 |

## Use the models in Python

```python
from imdb_sentiment.registry import load_model
from imdb_sentiment.explain import explain

model = load_model("models/bilstm")
model.predict_proba(["What a waste of a great cast."])  # array([0.08], dtype=float32)

exp = explain(model, "Not a bad film at all.", method="ig")
exp.top(3)  # [(word, score), ...]
```

## Put your fine-tuned DistilBERT in the demo

DistilBERT is about 255 MB, too big for the repository. To use it in a deployed app,
upload `models/distilbert` to a model repository on the Hugging Face Hub
(`huggingface-cli login`, then
`huggingface-cli upload your-hf-username/distilbert-imdb-sentiment models/distilbert`) and set the
`IMDB_DISTILBERT` secret (in Streamlit Cloud: *App settings → Secrets*):

```toml
IMDB_DISTILBERT = "your-hf-username/distilbert-imdb-sentiment"
```

Locally, the app picks up `models/distilbert` by itself.

## Project layout

```
src/imdb_sentiment/
  data.py         loading (Hugging Face, Stanford archive or CSV), cleaning, splits
  baseline.py     TF-IDF + logistic regression, with C chosen on the validation set
  lstm.py         BiLSTM: packed sequences, max+mean pooling, length-bucketed batches
  transformer.py  DistilBERT fine-tuning: head+tail truncation, AdamW, warm-up, AMP
  explain.py      occlusion and integrated gradients, mapped onto words; HTML rendering
  metrics.py      bootstrap intervals, calibration, McNemar
  errors.py       hard slices, confident mistakes, model agreement
  report.py       results/report.md and figures
  cli.py          the imdb-sentiment command
app/streamlit_app.py   Review Lens demo
models/                bundled baseline and BiLSTM (DistilBERT stays local)
results/               metrics, report and figures
docs/design-review.md  critique of the app's design and accessibility
MODEL_CARD.md          intended use, limitations and bias
```

## Design notes

- **Validation set.** 10% of the training split, stratified, is held out for choosing
  `C`, early stopping and picking the best epoch. The test set is used once, at the end.
- **Cleaning.** HTML line breaks and tags are stripped; case and punctuation are kept
  (exclamation marks carry sentiment; DistilBERT lowercases internally).
- **Tried and dropped: negation marking.** Prefixing the three words after "not", "never"
  and similar with `NOT_` (Pang et al., 2002) lowered validation accuracy by 0.2 to 0.4
  points here, and "Not a bad film at all, I was never bored" still came out negative, so
  the baseline uses plain word pairs, which already contain "not bad".
- **The baseline file is small** because the fitted vectoriser's list of pruned terms
  (`stop_words_`), which would add hundreds of MB, is dropped before saving.
- **LSTM weights are stored in float16** (half the size; probabilities move by under 0.001).
- **Colours** in the app and figures are colour-blind safe (blue and orange, or greyscale).

## References

- Maas, A. et al. (2011). *Learning Word Vectors for Sentiment Analysis.* ACL.
- Wang, S. and Manning, C. (2012). *Baselines and Bigrams: Simple, Good Sentiment and Topic Classification.* ACL.
- Pang, B., Lee, L. and Vaithyanathan, S. (2002). *Thumbs up? Sentiment Classification using Machine Learning Techniques.* EMNLP.
- Sanh, V. et al. (2019). *DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter.* arXiv:1910.01108.
- Sun, C. et al. (2019). *How to Fine-Tune BERT for Text Classification?* CCL.
- Sundararajan, M. et al. (2017). *Axiomatic Attribution for Deep Networks.* ICML.

## Limitations

Sarcasm, negated negative words ("not bad at all") and very long reviews trip up the bundled
models; [`MODEL_CARD.md`](MODEL_CARD.md) lists what the models are and are not fit for.

## Licence

MIT. The IMDB dataset belongs to its authors; see the dataset page for its terms.
