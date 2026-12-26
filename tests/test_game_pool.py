"""ADR-023 change 1: the game pool is built by rule from the Phase 8b results (torch-free)."""

import hashlib
import importlib.util
import json
import math
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("bgp", REPO / "scripts/build_game_pool.py")
bgp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bgp)


def _run(tmp_path, name, scores, ckpt="c0"):
    frames = tmp_path / f"{name}.jsonl"
    rows = [
        {"id": f"{name}_{i}", "frame": "f", "a": f"a{name}{i}", "b": f"b{name}{i}"}
        for i in range(len(scores))
    ]
    frames.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    sha = hashlib.sha256(frames.read_bytes()).hexdigest()
    res = {
        "frames": {"sha256": sha},
        "checkpoint": {"sha256": ckpt},
        "per_triple": {
            "transformer": [
                {
                    "id": r["id"],
                    "a": r["a"],
                    "b": r["b"],
                    "contexts": [{"kind": "none", "i": 0, "score": s}],
                }
                for r, s in zip(rows, scores, strict=True)
            ]
        },
    }
    rp = tmp_path / f"{name}.json"
    rp.write_text(json.dumps(res), encoding="utf-8")
    return name, rp, frames


def test_balance_limit_matches_the_preregistered_rule():
    assert bgp.BALANCE_LIMIT == math.log(4.0)


def test_pool_keeps_exactly_the_balanced_triples(tmp_path):
    lim = math.log(4.0)
    runs = [
        _run(tmp_path, "r1", [0.0, lim, lim + 1e-9, -lim, -2.0]),
        _run(tmp_path, "r2", [5.0, -0.1]),
    ]
    pool, meta = bgp.build_pool(runs)
    assert [p["id"] for p in pool] == ["r1_0", "r1_1", "r1_3", "r2_1"]
    assert [r["n_balanced"] for r in meta["runs"]] == [3, 1]
    assert pool[-1]["source_run"] == "r2" and pool[-1]["s0"] == -0.1


def test_refuses_a_frames_file_that_was_not_scored(tmp_path):
    run = _run(tmp_path, "r1", [0.0])
    run[2].write_text(run[2].read_text() + "\n\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not the file that was scored"):
        bgp.build_pool([run])


def test_refuses_runs_from_different_checkpoints(tmp_path):
    with pytest.raises(ValueError, match="different checkpoint"):
        bgp.build_pool([_run(tmp_path, "r1", [0.0]), _run(tmp_path, "r2", [0.0], ckpt="c1")])


def test_repo_pool_matches_its_meta_and_the_runs():
    pool_path = REPO / "benchmarks/steering/game_pool.jsonl"
    meta = json.loads((REPO / "benchmarks/steering/game_pool_meta.json").read_text())
    assert hashlib.sha256(pool_path.read_bytes()).hexdigest() == meta["pool_sha256"]
    runs = [(n, REPO / r, REPO / f) for n, r, f in bgp.DEFAULT_RUNS]
    pool, _ = bgp.build_pool(runs)
    on_disk = [json.loads(x) for x in pool_path.read_text(encoding="utf-8").splitlines()]
    assert on_disk == pool and len(pool) == meta["n_pool"] == 87
