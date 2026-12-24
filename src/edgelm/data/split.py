"""Deterministic, input-order-independent split assignment and sampling by story key.

The story key is a SHA-1 hex digest of the lowercased, whitespace-collapsed story. Independent
hex windows of the same key drive independent decisions, so they never correlate:

- ``key[0:8]``   -> train/val/test split (roadmap §Phase 2 step 6)
- ``key[8:16]``  -> tokenizer training sample (train stories only)
- ``key[16:24]`` -> development subsample (``--sample-frac``)
"""

from __future__ import annotations

import hashlib
from typing import Literal

Split = Literal["train", "val", "test"]
N_BUCKETS = 10000


def story_key(text: str) -> str:
    """SHA-1 hex of ``text`` lowercased with all whitespace runs collapsed to one space."""
    canon = " ".join(text.lower().split())
    return hashlib.sha1(canon.encode("utf-8")).hexdigest()


def bucket(key: str, window: int = 0) -> int:
    """Bucket in [0, 10000) from hex window ``window`` (8 hex chars each) of ``key``."""
    start = 8 * window
    return int(key[start : start + 8], 16) % N_BUCKETS


def assign_split(key: str, val_frac: float = 0.005, test_frac: float = 0.005) -> Split:
    """test if bucket < test_frac*1e4; val if < (test_frac+val_frac)*1e4; else train."""
    b = bucket(key, 0)
    if b < test_frac * N_BUCKETS:
        return "test"
    if b < (test_frac + val_frac) * N_BUCKETS:
        return "val"
    return "train"


def in_sample(key: str, frac: float, window: int) -> bool:
    """Deterministic Bernoulli(frac) membership from hex window ``window`` of ``key``."""
    return bucket(key, window) < frac * N_BUCKETS


TOKENIZER_WINDOW = 1
DEV_SAMPLE_WINDOW = 2
