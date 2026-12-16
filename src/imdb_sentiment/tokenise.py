"""A small word tokeniser and vocabulary for the LSTM, plus the word spans used to show
explanations on the original text."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

# Words (with an optional apostrophe part, so "didn't" stays one token) and the two
# punctuation marks that carry sentiment.
TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[!?]")
WORD_RE = re.compile(r"\S+")

PAD, UNK = "<pad>", "<unk>"


def tokenise(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def token_spans(text: str) -> list[tuple[str, int, int]]:
    """Tokens with their character offsets in ``text``."""
    return [(m.group(0), m.start(), m.end()) for m in TOKEN_RE.finditer(text.lower())]


def word_spans(text: str) -> list[tuple[int, int]]:
    """Whitespace-separated words of ``text`` as (start, end) offsets."""
    return [(m.start(), m.end()) for m in WORD_RE.finditer(text)]


@dataclass
class Vocab:
    itos: list[str]

    def __post_init__(self) -> None:
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    @classmethod
    def build(cls, texts: Iterable[str], max_size: int = 40_000, min_freq: int = 2) -> Vocab:
        counts: Counter[str] = Counter()
        for t in texts:
            counts.update(tokenise(t))
        words = [w for w, c in counts.most_common() if c >= min_freq][: max_size - 2]
        return cls([PAD, UNK, *words])

    @property
    def pad_id(self) -> int:
        return 0

    @property
    def unk_id(self) -> int:
        return 1

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, text: str, max_len: int | None = None) -> list[int]:
        ids = [self.stoi.get(t, 1) for t in tokenise(text)]
        if max_len is not None:
            ids = ids[:max_len]
        return ids or [1]

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.itos), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Vocab:
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))
