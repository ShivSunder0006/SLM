"""n-gram contamination check (edgelm.data.contamination)."""

from __future__ import annotations

import random
import subprocess
import sys

import numpy as np
import pytest
from synthetic import make_story

from edgelm.data.contamination import compute_coverage, make_report, ngram_hashes


@pytest.fixture
def train_docs() -> list[str]:
    rng = random.Random(42)
    return [make_story(rng, 6) for _ in range(50)]


def test_exact_duplicate_coverage_one(train_docs):
    cov = compute_coverage([train_docs[3]], train_docs, workers=1)
    assert cov.tolist() == [1.0]


def test_case_and_punctuation_ignored(train_docs):
    variant = train_docs[3].upper().replace(".", "!").replace(",", "")
    assert compute_coverage([variant], train_docs, workers=1).tolist() == [1.0]


def test_unrelated_doc_coverage_zero(train_docs):
    unrelated = " ".join(f"zork{i} quux{i}" for i in range(40))
    assert compute_coverage([unrelated], train_docs, workers=1).tolist() == [0.0]


def test_partial_overlap_fraction():
    train = [" ".join(f"w{i}" for i in range(20))]  # 8 13-grams
    eval_doc = " ".join([f"w{i}" for i in range(13)] + ["x0", "x1"])  # 3 grams, 1 in train
    cov = compute_coverage([eval_doc], train, workers=1)
    assert cov[0] == pytest.approx(1 / 3)


def test_repeated_grams_not_double_counted():
    phrase = " ".join(f"w{i}" for i in range(13))
    eval_doc = f"{phrase} {phrase} " + " ".join(f"y{i}" for i in range(13))
    unique = np.unique(ngram_hashes(eval_doc))
    cov = compute_coverage([eval_doc], [phrase], workers=1)
    assert cov[0] == pytest.approx(1 / len(unique))


def test_short_doc_handling():
    short = "Tom ran to the park."  # 5 words < 13: one gram of the whole doc
    assert len(ngram_hashes(short)) == 1
    assert compute_coverage([short], ["tom ran to the park"], workers=1).tolist() == [1.0]
    assert compute_coverage([short], ["Tom ran to the park and back."], workers=1).tolist() == [0.0]
    assert compute_coverage(["...!!!"], ["anything here"], workers=1).tolist() == [0.0]
    assert len(ngram_hashes("")) == 0


def test_hashes_stable_across_processes():
    text = "Once upon a time, there was a little cat named Tom. He liked to play in the sun."
    here = ngram_hashes(text).tolist()
    code = (
        "from edgelm.data.contamination import ngram_hashes; "
        f"print(ngram_hashes({text!r}).tolist())"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout
    assert eval(out) == here  # noqa: S307 - our own subprocess output


def test_workers_match_single_process(train_docs):
    rng = random.Random(7)
    eval_docs = [train_docs[0], make_story(rng), train_docs[1][:80], "short one"]
    single = compute_coverage(eval_docs, train_docs, workers=1, chunk_size=7)
    multi = compute_coverage(eval_docs, train_docs, workers=2, chunk_size=7)
    assert np.array_equal(single, multi)


def test_report():
    rep = make_report(np.array([0.0, 0.05, 0.5, 0.8, 1.0]), 0.8)
    assert rep.n_eval == 5 and rep.n_flagged == 2
    assert rep.histogram == [2, 0, 0, 0, 0, 1, 0, 0, 1, 1]
    assert rep.mean_coverage == pytest.approx(0.47)
