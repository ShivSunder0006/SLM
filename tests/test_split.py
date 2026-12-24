"""Split assignment (edgelm.data.split)."""

from __future__ import annotations

import hashlib
import random

from edgelm.data.split import (
    DEV_SAMPLE_WINDOW,
    TOKENIZER_WINDOW,
    assign_split,
    bucket,
    in_sample,
    story_key,
)


def _keys(n: int) -> list[str]:
    return [hashlib.sha1(str(i).encode()).hexdigest() for i in range(n)]


def test_story_key_canonicalizes_case_and_whitespace():
    assert story_key("Tom  ran.\nThe End") == story_key("tom ran. the end")
    assert story_key("Tom ran.") != story_key("Tom ran!")


def test_assign_split_deterministic():
    for key in _keys(1000):
        assert assign_split(key) == assign_split(key)
    # bucket thresholds: < 50 test, < 100 val
    assert assign_split("00000000" + "f" * 32) == "test"  # bucket 0
    k_val = format(60, "08x") + "0" * 32  # bucket 60
    assert assign_split(k_val) == "val"
    k_train = format(100, "08x") + "0" * 32  # bucket 100
    assert assign_split(k_train) == "train"


def test_split_order_independent():
    texts = [f"Story number {i} about a cat." for i in range(2000)]
    a = {t: assign_split(story_key(t)) for t in texts}
    shuffled = texts[:]
    random.Random(1).shuffle(shuffled)
    b = {t: assign_split(story_key(t)) for t in shuffled}
    assert a == b


def test_split_fractions_approx():
    keys = _keys(100_000)
    splits = [assign_split(k) for k in keys]
    for name in ("val", "test"):
        frac = splits.count(name) / len(keys)
        assert abs(frac - 0.005) <= 0.1 * 0.005, (name, frac)


def test_duplicates_same_split():
    a, b = "Once upon a time, Tom ran.", "  ONCE upon a\ntime,   tom RAN. "
    assert story_key(a) == story_key(b)
    assert assign_split(story_key(a)) == assign_split(story_key(b))


def test_sample_windows_are_independent():
    keys = _keys(100_000)
    eval_keys = [k for k in keys if assign_split(k) != "train"]
    # the dev sample and the tokenizer sample are not biased toward/away from eval splits
    dev = sum(in_sample(k, 0.5, DEV_SAMPLE_WINDOW) for k in eval_keys) / len(eval_keys)
    tok = sum(in_sample(k, 0.25, TOKENIZER_WINDOW) for k in eval_keys) / len(eval_keys)
    assert 0.45 < dev < 0.55
    assert 0.20 < tok < 0.30
    assert bucket(keys[0], 0) != bucket(keys[0], 1) or bucket(keys[1], 0) != bucket(keys[1], 1)
