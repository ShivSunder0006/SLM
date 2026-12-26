"""Count-based token n-gram baseline for Phase 8b (ADR-022).

Interpolated absolute discounting over the train token stream, queried only for the contexts
and targets the experiment needs, so the counts for a 535M-token stream fit in memory:

    P_n(w | h) = max(c(h, w) - D, 0) / c(h) + D * N1+(h) / c(h) * P_{n-1}(w | h[1:])
    P_n(w | h) = P_{n-1}(w | h[1:])                        if c(h) = 0
    P_1(w)     = (c(w) + 1) / (N + V)                        (add-one unigram)

``c(h)`` counts occurrences of ``h`` followed by any token, and ``N1+(h)`` is the number of
distinct tokens that follow ``h``. Contexts are the last ``order - 1`` tokens. A context of up to
four 13-bit token ids is packed into one uint64, so matching is exact (no hash collisions). The
stream is read in chunks that overlap by ``order - 1`` tokens, so results do not depend on the
chunk size.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence

import numpy as np

BITS = 13  # 8192 = 2**13 token ids
MAX_ORDER = 5  # 4 context tokens x 13 bits = 52 bits fit in uint64


def pack(ctx: Sequence[int]) -> int:
    """Pack up to four token ids (oldest first) into one integer."""
    key = 0
    for j, t in enumerate(ctx):
        if not 0 <= int(t) < (1 << BITS):
            raise ValueError(f"token id {t} does not fit in {BITS} bits")
        key |= int(t) << (BITS * j)
    return key


def _window_keys(tokens: np.ndarray, k: int) -> np.ndarray:
    """Packed keys of every k-token window ``tokens[i:i+k]`` (length ``len - k + 1``)."""
    n = len(tokens) - k + 1
    keys = np.zeros(max(n, 0), dtype=np.uint64)
    for j in range(k):
        keys |= tokens[j : j + n].astype(np.uint64) << np.uint64(BITS * j)
    return keys


class NGramScorer:
    """Log-probabilities of chosen targets after chosen contexts, from counts over a stream."""

    def __init__(self, order: int = 5, discount: float = 0.75, vocab_size: int = 8192):
        if not 2 <= order <= MAX_ORDER:
            raise ValueError(f"order must be in 2..{MAX_ORDER}")
        if not 0 < discount < 1:
            raise ValueError("discount must be in (0, 1)")
        self.order, self.discount, self.vocab_size = order, discount, vocab_size
        self.unigram: np.ndarray | None = None
        self.n_tokens = 0
        # (k, packed context) -> {next token: count}, for the queried contexts only
        self.follow: dict[tuple[int, int], dict[int, int]] = {}

    def _needed(self, contexts: Sequence[Sequence[int]]) -> dict[int, set[int]]:
        need: dict[int, set[int]] = defaultdict(set)
        for ctx in contexts:
            for k in range(1, self.order):
                if len(ctx) >= k:
                    need[k].add(pack(ctx[-k:]))
        return need

    def fit(self, tokens: np.ndarray, contexts: Sequence[Sequence[int]], chunk: int = 50_000_000):
        """Count the stream once, keeping follow-counts only for the ``contexts``' suffixes."""
        tokens = np.asarray(tokens)
        need = self._needed(contexts)
        need_arr = {k: np.fromiter(sorted(v), dtype=np.uint64) for k, v in need.items()}
        follow: dict[tuple[int, int], dict[int, int]] = defaultdict(lambda: defaultdict(int))
        self.unigram = np.zeros(self.vocab_size, dtype=np.int64)
        for start in range(0, len(tokens), max(chunk, 1)):  # chunked: no full int64 copy
            part = np.asarray(tokens[start : start + chunk], dtype=np.int64)
            self.unigram += np.bincount(part, minlength=self.vocab_size)
        self.n_tokens = int(len(tokens))
        overlap = self.order - 1
        step = max(chunk, overlap + 1)
        for start in range(0, len(tokens), step):
            # a window of k context tokens plus its next token, starting in [start, start+step)
            part = np.asarray(tokens[start : start + step + overlap], dtype=np.int64)
            for k, arr in need_arr.items():
                n = min(step, len(part) - k)  # windows starting in this chunk that have a next
                if n <= 0:
                    continue
                keys = _window_keys(part[: n + k - 1], k)
                hit = np.nonzero(np.isin(keys, arr))[0]
                if len(hit) == 0:
                    continue
                nxt = part[hit + k]
                pairs, counts = np.unique(
                    np.stack([keys[hit].astype(np.int64), nxt]), axis=1, return_counts=True
                )
                for (key, t), c in zip(pairs.T, counts, strict=True):
                    follow[(k, int(key))][int(t)] += int(c)
        self.follow = {key: dict(v) for key, v in follow.items()}
        return self

    def _p(self, ctx: Sequence[int], w: int) -> float:
        if self.unigram is None:
            raise RuntimeError("call fit() first")
        p = (self.unigram[w] + 1.0) / (self.n_tokens + self.vocab_size)
        for k in range(1, self.order):  # lowest order first, each interpolates the one below
            if len(ctx) < k:
                break
            f = self.follow.get((k, pack(ctx[-k:])))
            if not f:
                continue
            total = sum(f.values())
            d = self.discount
            p = max(f.get(w, 0) - d, 0.0) / total + d * len(f) / total * p
        return p

    def counts(self, ctx: Sequence[int], w: int) -> dict:
        """Raw follow-counts of ``w`` after the longest suffix of ``ctx`` that was seen."""
        for k in range(min(self.order - 1, len(ctx)), 0, -1):
            f = self.follow.get((k, pack(ctx[-k:])))
            if f:
                return {"context_tokens": k, "count": f.get(w, 0), "context_count": sum(f.values())}
        return {"context_tokens": 0, "count": int(self.unigram[w]), "context_count": self.n_tokens}

    def __call__(
        self, contexts: Sequence[Sequence[int]], targets: Sequence[tuple[int, int]]
    ) -> np.ndarray:
        """Log-probabilities ``[n, 2]`` of each context's two targets."""
        return np.array(
            [
                [math.log(self._p(c, a)), math.log(self._p(c, b))]
                for c, (a, b) in zip(contexts, targets, strict=True)
            ],
            dtype=np.float64,
        )
