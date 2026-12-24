"""Train -> eval n-gram contamination check.

An n-gram is ``n`` consecutive words after lowercasing and deleting ASCII punctuation; each is
hashed with blake2b (8-byte digest, little-endian uint64). A doc with fewer than ``n`` words is
treated as a single gram (all its words). Coverage of an eval doc is the fraction of its
*unique* n-gram hashes that occur anywhere in train (unique, so repeated phrases are not
double counted). Docs with no words have coverage 0.

The train corpus is streamed once in chunks. Each chunk returns only the eval hashes it hit, so
the result is a set union and does not depend on chunk or worker order.
"""

from __future__ import annotations

import hashlib
import string
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass

import numpy as np

_PUNCT_DELETE = str.maketrans("", "", string.punctuation)
HIST_BINS = np.linspace(0.0, 1.0, 11)

_EVAL_HASHES: np.ndarray | None = None  # set in worker processes


def _words(text: str) -> list[str]:
    return text.lower().translate(_PUNCT_DELETE).split()


def _hash(gram: str) -> int:
    return int.from_bytes(hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest(), "little")


def ngram_hashes(text: str, n: int = 13) -> np.ndarray:
    """uint64 hashes of every word n-gram of ``text`` (in position order, with repeats)."""
    words = _words(text)
    if not words:
        return np.zeros(0, dtype=np.uint64)
    if len(words) < n:
        grams = [" ".join(words)]
    else:
        grams = [" ".join(words[i : i + n]) for i in range(len(words) - n + 1)]
    return np.fromiter((_hash(g) for g in grams), dtype=np.uint64, count=len(grams))


def _chunked(it: Iterable[str], size: int) -> Iterator[list[str]]:
    chunk: list[str] = []
    for doc in it:
        chunk.append(doc)
        if len(chunk) >= size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def _init_worker(eval_hashes: np.ndarray) -> None:
    global _EVAL_HASHES
    _EVAL_HASHES = eval_hashes


def _chunk_hits(args: tuple[list[str], int]) -> np.ndarray:
    docs, n = args
    assert _EVAL_HASHES is not None
    parts = [ngram_hashes(d, n) for d in docs]
    if not parts:
        return np.zeros(0, dtype=np.uint64)
    return np.intersect1d(np.concatenate(parts), _EVAL_HASHES)


def compute_coverage(
    eval_docs: list[str],
    train_iter: Iterable[str],
    n: int = 13,
    workers: int = 4,
    chunk_size: int = 2000,
) -> np.ndarray:
    """Per-eval-doc fraction of unique n-gram hashes present in train (float64 array)."""
    per_doc = [np.unique(ngram_hashes(d, n)) for d in eval_docs]
    if per_doc:
        eval_all = np.unique(np.concatenate(per_doc))
    else:
        eval_all = np.zeros(0, dtype=np.uint64)
    hit = np.zeros(len(eval_all), dtype=bool)

    def mark(hits: np.ndarray) -> None:
        if len(hits):
            hit[np.searchsorted(eval_all, hits)] = True

    tasks = ((chunk, n) for chunk in _chunked(train_iter, chunk_size))
    if workers <= 1:
        _init_worker(eval_all)
        for task in tasks:
            mark(_chunk_hits(task))
    else:
        import multiprocessing as mp

        with mp.get_context().Pool(workers, initializer=_init_worker, initargs=(eval_all,)) as pool:
            for hits in pool.imap_unordered(_chunk_hits, tasks, chunksize=1):
                mark(hits)

    coverage = np.zeros(len(eval_docs), dtype=np.float64)
    for i, doc_hashes in enumerate(per_doc):
        if len(doc_hashes):
            coverage[i] = hit[np.searchsorted(eval_all, doc_hashes)].mean()
    return coverage


@dataclass(frozen=True)
class ContaminationReport:
    n_eval: int
    n_flagged: int
    threshold: float
    histogram: list[int]  # counts over [0,0.1), [0.1,0.2), ..., [0.9,1.0]
    mean_coverage: float

    def to_dict(self) -> dict:
        d = asdict(self)
        d["histogram_bin_edges"] = [round(float(x), 1) for x in HIST_BINS]
        return d


def make_report(coverage: np.ndarray, threshold: float) -> ContaminationReport:
    hist, _ = np.histogram(coverage, bins=HIST_BINS)
    return ContaminationReport(
        n_eval=int(len(coverage)),
        n_flagged=int((coverage >= threshold).sum()),
        threshold=float(threshold),
        histogram=[int(x) for x in hist],
        mean_coverage=float(coverage.mean()) if len(coverage) else 0.0,
    )
