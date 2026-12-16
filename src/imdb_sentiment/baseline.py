"""TF-IDF + logistic regression baseline.

Word uni- and bigrams with sublinear term frequency are a strong classical baseline on
IMDB (around 90% test accuracy), and the model is small enough to ship inside the repo
for the demo app.
"""

from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .base import SentimentModel


def _logreg(c: float) -> LogisticRegression:
    """L2 logistic regression with inverse strength ``c``.

    scikit-learn 1.10 renamed ``C`` to ``alpha = 1 / C``; support both.
    """
    try:
        return LogisticRegression(alpha=1.0 / c, max_iter=3000)
    except TypeError:
        return LogisticRegression(C=c, max_iter=3000)


def _strength(clf: LogisticRegression) -> float:
    alpha = getattr(clf, "alpha", None)
    return float(1.0 / alpha) if isinstance(alpha, (int, float)) and alpha else float(clf.C)


class TfidfLogReg(SentimentModel):
    name = "tfidf-logreg"
    display_name = "TF-IDF + logistic regression"

    def __init__(self, pipeline: Pipeline, info: dict | None = None):
        self.pipeline = pipeline
        self.info = info or {}

    @staticmethod
    def build(
        c: float = 4.0, max_features: int | None = 200_000, ngram_max: int = 2, min_df: int = 2
    ) -> Pipeline:
        return Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        lowercase=True,
                        ngram_range=(1, ngram_max),
                        min_df=min_df,
                        max_df=0.9,
                        sublinear_tf=True,
                        max_features=max_features,
                        token_pattern=r"(?u)\b\w[\w']*\b",
                        dtype=np.float32,
                    ),
                ),
                ("clf", _logreg(c)),
            ]
        )

    @classmethod
    def fit(
        cls,
        train_texts,
        train_labels,
        val_texts=None,
        val_labels=None,
        c_grid=(2.0, 8.0, 32.0, 128.0),
        max_features: int | None = 200_000,
        verbose: bool = True,
    ) -> TfidfLogReg:
        """Fit, choosing ``C`` on the validation set when one is given."""
        start = time.perf_counter()
        grid = list(c_grid) if val_texts is not None else [c_grid[len(c_grid) // 2]]
        best, best_acc, scores = None, -1.0, {}
        for c in grid:
            pipe = cls.build(c=c, max_features=max_features).fit(train_texts, train_labels)
            if val_texts is None:
                best = pipe
                break
            acc = float((pipe.predict(val_texts) == np.asarray(val_labels)).mean())
            scores[str(c)] = round(acc, 4)
            if verbose:
                print(f"  C={c:<5} val accuracy {acc:.4f}")
            if acc > best_acc:
                best, best_acc = pipe, acc
        # The fitted vectoriser keeps every pruned term in ``stop_words_``; dropping it
        # shrinks the saved model from hundreds of MB to a few MB.
        if hasattr(best.named_steps["tfidf"], "stop_words_"):
            best.named_steps["tfidf"].stop_words_ = None
        info = {
            "C": _strength(best.named_steps["clf"]),
            "val_accuracy_by_C": scores,
            "vocabulary_size": len(best.named_steps["tfidf"].vocabulary_),
            "train_seconds": round(time.perf_counter() - start, 1),
        }
        return cls(best, info)

    def predict_proba(self, texts) -> np.ndarray:
        texts = list(texts)
        if not texts:
            return np.zeros(0, dtype=np.float32)
        return self.pipeline.predict_proba(texts)[:, 1].astype(np.float32)

    def top_features(self, k: int = 20) -> dict[str, list[tuple[str, float]]]:
        """The n-grams with the largest positive and negative weights."""
        vocab = self.pipeline.named_steps["tfidf"].get_feature_names_out()
        coef = self.pipeline.named_steps["clf"].coef_[0]
        order = np.argsort(coef)
        return {
            "positive": [(str(vocab[i]), float(coef[i])) for i in order[::-1][:k]],
            "negative": [(str(vocab[i]), float(coef[i])) for i in order[:k]],
        }

    def save(self, directory: str | Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "model.joblib"
        joblib.dump({"pipeline": self.pipeline, "info": self.info}, path, compress=3)
        return path

    @classmethod
    def load(cls, directory: str | Path) -> TfidfLogReg:
        blob = joblib.load(Path(directory) / "model.joblib")
        return cls(blob["pipeline"], blob.get("info"))
