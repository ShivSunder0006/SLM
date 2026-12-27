"""The arithmetic coder in benchmarks/compression.py is lossless and near the ideal size."""

import importlib.util
import math
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "compression_bench", Path(__file__).resolve().parents[1] / "benchmarks" / "compression.py"
)
comp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(comp)


def _round_trip(logits: np.ndarray, symbols: np.ndarray) -> tuple[list[int], int, float]:
    cums = [comp.cumulative(row) for row in logits]
    enc, ideal = comp.Encoder(), 0.0
    for c, s in zip(cums, symbols, strict=True):
        enc.encode(int(c[s]), int(c[s + 1]), int(c[-1]))
        ideal -= math.log2((c[s + 1] - c[s]) / c[-1])
    blob = enc.finish()
    dec = comp.Decoder(blob)
    return [dec.decode(c) for c in cums], len(blob), ideal


def test_round_trip_and_size():
    rng = np.random.default_rng(0)
    for scale in (0.1, 3.0, 12.0):
        logits = rng.normal(size=(300, 500)).astype(np.float32) * scale
        symbols = rng.integers(0, 500, size=300)
        out, n_bytes, ideal = _round_trip(logits, symbols)
        assert out == symbols.tolist()
        assert ideal / 8 <= n_bytes <= ideal / 8 + 2


def test_impossible_tokens_are_still_codable():
    logits = np.full((50, 8192), -1000.0, dtype=np.float32)
    logits[:, 0] = 1000.0
    symbols = np.r_[np.zeros(25, dtype=int), np.full(25, 8191)]
    out, _, _ = _round_trip(logits, symbols)
    assert out == symbols.tolist()
