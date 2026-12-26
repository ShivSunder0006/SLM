"""ADR-023 change 2: relative scoring recomputed from stored Phase 8b scores (torch-free)."""

import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rs", REPO / "scripts/relative_scoring.py")
rs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rs)


def _tr(s0, a, b, far_a, far_b, ab, ba, neutral):
    ctx = [{"kind": "none", "i": 0, "score": s0}]
    for kind, xs in (
        ("clue_a", a),
        ("clue_b", b),
        ("far_a", far_a),
        ("far_b", far_b),
        ("seq_ab", ab),
        ("seq_ba", ba),
        ("clue_neutral", neutral),
    ):
        ctx += [{"kind": kind, "i": i, "score": x} for i, x in enumerate(xs)]
    return {"id": "x", "a": "a", "b": "b", "contexts": ctx}


def test_relative_and_raw_rates_handmade():
    # s0 = 1.0: a clue for a at 0.5 is a raw win (0.5 > 0) but a relative loss (-0.5).
    tr = _tr(1.0, [0.5, 2.0], [0.0, 1.5], [1.2], [0.8], [0.9], [1.1], [1.0, 2.0])
    rel = rs.rates([tr], relative=True)
    raw = rs.rates([tr], relative=False)
    assert rel["win_rate"] == 2 / 4  # a: 2.0 up; b: 0.0 down
    assert raw["win_rate"] == 2 / 4  # a: 0.5, 2.0 > 0; b: none < 0
    assert rel["far_win_rate"] == 1.0 and raw["far_win_rate"] == 0.5
    assert rel["last_clue_win_rate"] == 1.0  # ab ends on b: 0.9 < 1.0; ba ends on a: 1.1 > 1.0
    assert rel["neutral_flip_rate"] == 0.5  # |0| no, |1.0| > ln 2 yes
    assert rel["mean_swing"] == pytest.approx((0.5 + 1.0 + 1.0 + 0.5) / 4)
    assert rel["mean_neutral_swing"] == pytest.approx(0.5)


def test_repo_results_match_a_recompute():
    out = json.loads((REPO / "benchmarks/results/relative_scoring.json").read_text())
    meta = json.loads((REPO / "benchmarks/steering/game_pool_meta.json").read_text())
    assert out["pool_sha256"] == meta["pool_sha256"] and out["n_pool"] == 87
    pool = [
        json.loads(x)
        for x in (REPO / "benchmarks/steering/game_pool.jsonl").read_text("utf-8").splitlines()
    ]
    results = {r["run"]: json.loads((REPO / r["result"]).read_text("utf-8")) for r in meta["runs"]}
    assert rs.recompute(pool, results) == out["scorers"]
    # cross-check: raw rates on the run-2 triples equal the run-2 report's numbers
    run2 = results["phase8b_run2"]
    t = out["scorers"]["transformer_on_assoc_triples"]["raw"]
    assert t["win_rate"] == pytest.approx(run2["transformer"]["win_rate"])
    assert t["far_win_rate"] == pytest.approx(run2["transformer"]["far_win_rate"])
