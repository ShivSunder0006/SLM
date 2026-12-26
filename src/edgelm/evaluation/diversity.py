"""Diversity and repetition metrics on word n-grams (Phase 8).

Words: the text lowercased, every ASCII punctuation character removed (``string.punctuation``,
so "don't" becomes "dont"), then split on whitespace. N-grams never cross text boundaries.
"""

from __future__ import annotations

import string
from collections.abc import Iterable, Sequence

_PUNCT_DELETE = str.maketrans("", "", string.punctuation)


def words(text: str) -> list[str]:
    return text.lower().translate(_PUNCT_DELETE).split()


def ngrams(tokens: Sequence[str], n: int) -> list[tuple[str, ...]]:
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def distinct_n(texts: Iterable[str], n: int) -> float:
    """Corpus-level distinct-n: unique n-grams across all texts / total n-grams (0 if none)."""
    unique: set[tuple[str, ...]] = set()
    total = 0
    for t in texts:
        grams = ngrams(words(t), n)
        total += len(grams)
        unique.update(grams)
    return len(unique) / total if total else 0.0


def rep_n(text: str, n: int = 4) -> float:
    """Within-text repetition: 1 - unique n-grams / total n-grams (0 if the text has none)."""
    grams = ngrams(words(text), n)
    return 1.0 - len(set(grams)) / len(grams) if grams else 0.0
