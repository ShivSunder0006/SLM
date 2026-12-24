"""P4-AC1 / P4-AC7: two-rank gloo DDP on CPU (spawned processes, FP32)."""

from __future__ import annotations

import sys

import pytest

torch = pytest.importorskip("torch")

from train_helpers import spawn_train, tiny_exp_cfg  # noqa: E402

from edgelm.training.checkpoint import find_latest_complete  # noqa: E402

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="gloo multi-process tests run on Linux (CI / container)"
)


def test_two_rank_params_identical_after_steps(tiny_data, tmp_path):
    # 20 steps; grad_accum 2 exercises no_sync on the first micro-step of each step
    cfg = tiny_exp_cfg(
        tiny_data,
        tmp_path / "ckpt",
        total_tokens=2 * 2 * 2 * 32 * 20,
        grad_accum_steps=2,
        eval_every=5,
        ckpt_every=10,
    )
    r0, r1 = spawn_train(tmp_path, "ddp", cfg, options={"checksums": True})
    assert len(r0["checksums"]) == 20
    assert r0["checksums"] == r1["checksums"]  # bit-identical parameters after every step
    assert len(set(r0["checksums"])) == 20  # and they actually changed
    assert r0["losses"] != r1["losses"]  # different data per rank
    assert r0["summary"]["step"] == r1["summary"]["step"] == 20
    assert r0["summary"]["stop_reason"] == "done"
    assert r0["data_state"] == r1["data_state"]


def test_graceful_stop_same_step_all_ranks(tiny_data, tmp_path):
    cfg = tiny_exp_cfg(tiny_data, tmp_path / "ckpt", total_tokens=2 * 2 * 32 * 50)
    r0, r1 = spawn_train(tmp_path, "stop", cfg, options={"stop_at": 7, "fake_hub": True})
    for r in (r0, r1):
        assert r["summary"]["step"] == 7
        assert r["summary"]["stop_reason"] == "signal"
        assert len(r["losses"]) == 7
    latest = find_latest_complete(tmp_path / "ckpt")
    assert latest is not None and latest.name == "step_7"
    calls = r0["hub_calls"]
    assert ["submit", "step_7"] in calls
    assert calls.index(["wait"]) > calls.index(["submit", "step_7"])  # upload joined at exit
    assert r1["hub_calls"] is None  # only rank 0 talks to the Hub
