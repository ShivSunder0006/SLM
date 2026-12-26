"""Clue-aware supplementary baseline for Phase 8b run 2 (ADR-022 addendum; not an AC).

The pre-registered n-gram baseline cannot see a clue: its context is the last 4 tokens, which
are always inside the frame. This baseline adds story-level word association, so a clue can
move it:

    score(a vs b) = ngram log-odds + sum over distinct context tokens w of
                    log P(w | story has a) - log P(w | story has b)
    P(w | story has t) = (D(w, t) + 1) / (D(t) + 2)

``D(t)`` is the number of train stories containing token ``t``; ``D(w, t)`` the number that
contain both. Only tokens present in the context count (absent words are ignored), and special
tokens are skipped. It is order-free, so filler sentences and clue order cannot change it except
through the tokens they add.

Counting uses dense per-chunk indicator matrices restricted to the target tokens and the tokens
that occur in the queried contexts, so a pass over 2.7M train stories stays small.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from edgelm.tokenizer.special_tokens import BOS_ID, EOS_ID, PAD_ID

SPECIAL = frozenset({BOS_ID, EOS_ID, PAD_ID})


class DocAssocScorer:
    """N-gram log-probabilities plus story co-occurrence evidence from the context's tokens."""

    def __init__(self, base, vocab_size: int = 8192):
        self.base, self.vocab_size = base, vocab_size
        self.targets: np.ndarray | None = None
        self.words: np.ndarray | None = None
        self.d_t: np.ndarray | None = None  # [T]
        self.d_wt: np.ndarray | None = None  # [T, W]
        self.n_docs = 0

    def fit(
        self,
        tokens: np.ndarray,
        offsets: np.ndarray,
        targets: Sequence[int],
        contexts: Sequence[Sequence[int]],
        docs_per_chunk: int = 20_000,
    ):
        self.targets = np.array(sorted(set(int(t) for t in targets)), dtype=np.int64)
        words = {int(w) for c in contexts for w in c} - SPECIAL
        self.words = np.array(sorted(words), dtype=np.int64)
        t_col = np.full(self.vocab_size, -1, dtype=np.int64)
        t_col[self.targets] = np.arange(len(self.targets))
        w_col = np.full(self.vocab_size, -1, dtype=np.int64)
        w_col[self.words] = np.arange(len(self.words))
        offsets = np.asarray(offsets, dtype=np.int64)
        ends = np.append(offsets[1:], len(tokens))
        d_wt = np.zeros((len(self.targets), len(self.words)), dtype=np.float64)
        d_t = np.zeros(len(self.targets), dtype=np.float64)
        for d0 in range(0, len(offsets), docs_per_chunk):
            d1 = min(d0 + docs_per_chunk, len(offsets))
            lo, hi = int(offsets[d0]), int(ends[d1 - 1])
            part = np.asarray(tokens[lo:hi], dtype=np.int64)
            doc = np.repeat(np.arange(d1 - d0), ends[d0:d1] - offsets[d0:d1])
            tm = np.zeros((d1 - d0, len(self.targets)), dtype=np.float32)
            wm = np.zeros((d1 - d0, len(self.words)), dtype=np.float32)
            ti, wi = t_col[part], w_col[part]
            tm[doc[ti >= 0], ti[ti >= 0]] = 1.0  # presence, not counts
            wm[doc[wi >= 0], wi[wi >= 0]] = 1.0
            d_wt += (tm.T @ wm).astype(np.float64)
            d_t += tm.sum(axis=0)
        self.d_wt, self.d_t, self.n_docs = d_wt, d_t, len(offsets)
        return self

    def _evidence(self, ctx: Sequence[int], t: int) -> float:
        ti = int(np.searchsorted(self.targets, t))
        if ti >= len(self.targets) or self.targets[ti] != t:
            raise KeyError(f"target {t} was not fitted")
        ws = sorted({int(w) for w in ctx} - SPECIAL)
        wi = np.searchsorted(self.words, ws)
        ok = (wi < len(self.words)) & (self.words[np.minimum(wi, len(self.words) - 1)] == ws)
        if not ok.all():
            raise KeyError("a context token was not fitted")
        denom = self.d_t[ti] + 2.0
        return float(np.sum(np.log((self.d_wt[ti, wi] + 1.0) / denom)))

    def __call__(
        self, contexts: Sequence[Sequence[int]], targets: Sequence[tuple[int, int]]
    ) -> np.ndarray:
        if self.d_wt is None:
            raise RuntimeError("call fit() first")
        base = self.base(contexts, targets)
        ev = np.array(
            [
                [self._evidence(c, a), self._evidence(c, b)]
                for c, (a, b) in zip(contexts, targets, strict=True)
            ],
            dtype=np.float64,
        )
        out = base + ev
        if not np.isfinite(out).all():
            raise FloatingPointError("non-finite association score")
        return out


def assoc_evidence_from_counts(d_wt: float, d_t: float) -> float:
    """``log P(w | story has t)`` from raw counts (used by the tests)."""
    return math.log((d_wt + 1.0) / (d_t + 2.0))
