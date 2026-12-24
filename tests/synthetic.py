"""Synthetic TinyStories-like text for tests (no network, deterministic)."""

from __future__ import annotations

import random

_WORDS = (
    "the a little big red blue happy sad cat dog bird fish tree park ball girl boy mom dad "
    "friend sun moon star house garden river hill box toy cake apple car boat hat shoe book "
    "ran jumped played saw found liked wanted said looked smiled cried laughed walked swam "
    "flew sang ate gave took made helped shared hugged opened closed and but so then because "
    "very too always never one day once upon time there was named lived near with to in on "
    "under over after before every all some many happy kind brave shy funny quiet loud soft"
).split()
_NAMES = ("Tom", "Lily", "Ben", "Sue", "Max", "Mia", "Sam", "Anna", "Tim", "Zoe")


def make_story(rng, n_sentences: int | None = None) -> str:
    """A random synthetic story (ASCII, curly quotes, newlines, digits)."""
    assert isinstance(rng, random.Random)
    sents = []
    for _ in range(n_sentences or rng.randint(3, 8)):
        words = [rng.choice(_WORDS) for _ in range(rng.randint(5, 14))]
        if rng.random() < 0.3:
            words.insert(0, rng.choice(_NAMES))
        sent = " ".join(words)
        sent = sent[0].upper() + sent[1:]
        r = rng.random()
        if r < 0.15:
            sent = f"\u201c{sent}!\u201d said {rng.choice(_NAMES)}."
        elif r < 0.25:
            sent = f"{sent}, {rng.randint(1, 99)} times."
        elif r < 0.35:
            sent = f"{sent}?"
        else:
            sent += "."
        sents.append(sent)
    paras, cur = [], []
    for s in sents:
        cur.append(s)
        if rng.random() < 0.3:
            paras.append(" ".join(cur))
            cur = []
    if cur:
        paras.append(" ".join(cur))
    return "\n".join(paras)
