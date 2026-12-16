"""Word-level explanations.

Two methods, both reported on the whitespace-separated words of the original review so
that every model is shown the same way:

* **Occlusion** (model-agnostic, works for all three models): drop one word at a time and
  measure how much the positive probability falls. A positive score means the word
  pushed the prediction towards *positive*.
* **Integrated gradients** (Sundararajan et al., 2017; LSTM and DistilBERT): integrate
  the gradient of the positive logit along a straight path from a neutral baseline
  embedding to the real one. Token scores are summed into the words that contain them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .base import SentimentModel
from .tokenise import word_spans


@dataclass
class Explanation:
    text: str
    probability: float
    words: list[tuple[int, int]]  # character spans in ``text``
    scores: np.ndarray  # one score per word; > 0 pushes towards positive
    method: str

    def top(self, k: int = 10) -> list[tuple[str, float]]:
        order = np.argsort(-np.abs(self.scores))[:k]
        return [
            (self.text[s:e], float(self.scores[i]))
            for i, (s, e) in ((i, self.words[i]) for i in order)
        ]

    def as_records(self) -> list[dict]:
        return [
            {"word": self.text[s:e], "start": s, "end": e, "score": float(sc)}
            for (s, e), sc in zip(self.words, self.scores, strict=True)
        ]


def occlusion(
    model: SentimentModel, text: str, max_words: int = 400, batch_size: int = 128
) -> Explanation:
    """Leave-one-word-out importance. Costs one forward pass per word (batched)."""
    words = word_spans(text)[:max_words]
    base = float(model.predict_proba([text])[0])
    if not words:
        return Explanation(text, base, [], np.zeros(0, dtype=np.float32), "occlusion")
    variants = [text[:s] + text[e:] for s, e in words]
    probs = np.concatenate(
        [
            model.predict_proba(variants[i : i + batch_size])
            for i in range(0, len(variants), batch_size)
        ]
    )
    return Explanation(text, base, words, (base - probs).astype(np.float32), "occlusion")


def integrated_gradients(forward, inputs, baseline, steps: int = 32, chunk: int = 16):
    """Integrated gradients for a single example.

    ``forward`` maps a batch of embeddings ``(b, seq, dim)`` to one logit per row;
    ``inputs`` and ``baseline`` have shape ``(1, seq, dim)``. Returns one score per
    position: ``sum_d (x - x') * mean_alpha dF/dx``, using the midpoint rule.
    """
    import torch

    alphas = (torch.arange(steps, device=inputs.device, dtype=inputs.dtype) + 0.5) / steps
    diff = (inputs - baseline).detach()
    grads = torch.zeros_like(inputs)
    for i in range(0, steps, chunk):
        a = alphas[i : i + chunk].view(-1, 1, 1)
        path = (baseline + a * diff).detach().requires_grad_(True)
        out = forward(path).sum()
        (g,) = torch.autograd.grad(out, path)
        grads += g.sum(0, keepdim=True)
    attributions = (diff * grads / steps).sum(-1)[0]
    return attributions.detach().float().cpu().numpy()


def gradients_to_words(
    text: str, token_spans: list[tuple[int, int]], token_scores: np.ndarray
) -> tuple[list[tuple[int, int]], np.ndarray]:
    """Sum token scores into the whitespace words whose span contains each token."""
    words = word_spans(text)
    scores = np.zeros(len(words), dtype=np.float32)
    starts = np.array([s for s, _ in words]) if words else np.zeros(0)
    for (s, _e), sc in zip(token_spans, token_scores, strict=True):
        j = int(np.searchsorted(starts, s, side="right")) - 1
        if 0 <= j < len(words) and words[j][0] <= s < words[j][1]:
            scores[j] += sc
    return words, scores


def integrated_gradients_explanation(
    model: SentimentModel, text: str, steps: int = 32
) -> Explanation:
    spans, token_scores = model.gradient_attributions(text, steps=steps)
    words, scores = gradients_to_words(text, spans, np.asarray(token_scores))
    prob = float(model.predict_proba([text])[0])
    return Explanation(text, prob, words, scores, "integrated-gradients")


def explain(model: SentimentModel, text: str, method: str = "occlusion", **kw) -> Explanation:
    if method == "occlusion":
        return occlusion(model, text, **kw)
    if method in {"ig", "integrated-gradients"}:
        return integrated_gradients_explanation(model, text, **kw)
    raise ValueError(f"unknown method {method!r}")


def to_html(exp: Explanation, scale: float | None = None) -> str:
    """Inline HTML with each word shaded by its score.

    Blue for positive and orange for negative, a colour-blind-safe pair; the sign is also
    given in each word's tooltip so colour is never the only cue.
    """
    import html

    if not exp.words:
        return html.escape(exp.text)
    scale = scale or float(np.max(np.abs(exp.scores))) or 1.0
    parts, last = [], 0
    for (s, e), sc in zip(exp.words, exp.scores, strict=True):
        parts.append(html.escape(exp.text[last:s]))
        strength = min(1.0, abs(float(sc)) / scale)
        rgb = "37, 99, 235" if sc > 0 else "234, 88, 12"
        sign = "towards positive" if sc > 0 else "towards negative"
        word = html.escape(exp.text[s:e])
        if strength < 0.05:
            parts.append(word)
        else:
            parts.append(
                f'<span class="w" title="{sc:+.3f} ({sign})" '
                f'style="background: rgba({rgb}, {0.12 + 0.68 * strength:.2f})">{word}</span>'
            )
        last = e
    parts.append(html.escape(exp.text[last:]))
    return "".join(parts)
