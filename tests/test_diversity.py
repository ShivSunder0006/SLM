"""Phase 8 diversity metrics on hand-made texts."""

from __future__ import annotations

import pytest

from edgelm.evaluation.diversity import distinct_n, rep_n, words


def test_words_lowercase_and_strip_punctuation():
    assert words("The cat, sat!  Don't\nrun.") == ["the", "cat", "sat", "dont", "run"]


def test_distinct_handmade():
    texts = ["The cat sat.", "the cat ran"]
    assert distinct_n(texts, 1) == pytest.approx(4 / 6)  # the, cat, sat, ran of 6
    assert distinct_n(texts, 2) == pytest.approx(3 / 4)  # (the cat) twice
    assert distinct_n(texts, 3) == pytest.approx(2 / 2)
    assert distinct_n(["a b", "b c"], 2) == 1.0  # no n-gram across text boundaries


def test_rep4_handmade():
    assert rep_n("a b c d a b c d", 4) == pytest.approx(1 - 4 / 5)
    assert rep_n("one two three four five", 4) == 0.0
    assert rep_n("la la la la la la", 4) == pytest.approx(1 - 1 / 3)


def test_empty_text():
    assert rep_n("", 4) == 0.0
    assert rep_n("too short", 4) == 0.0
    assert distinct_n([""], 1) == 0.0
    assert distinct_n([], 2) == 0.0
    assert distinct_n(["", "!!!"], 1) == 0.0
