"""The interface every model implements, so evaluation, explanation and the app treat
the baseline, the LSTM and DistilBERT the same way."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np


class SentimentModel(ABC):
    name: str = "model"
    display_name: str = "Model"
    info: dict

    @abstractmethod
    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        """Probability that each text is positive, shape ``(n,)``."""

    def predict(self, texts: Sequence[str], threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(texts) >= threshold).astype(int)

    def gradient_attributions(self, text: str, steps: int = 32):  # pragma: no cover - default
        """Integrated-gradients word scores; only neural models implement this."""
        raise NotImplementedError(f"{self.display_name} has no gradient attributions")

    @property
    def supports_gradients(self) -> bool:
        return type(self).gradient_attributions is not SentimentModel.gradient_attributions
