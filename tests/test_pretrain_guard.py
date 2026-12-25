"""Phase 7: the unattended session guard (scripts/pretrain_guard.py). No torch, no network."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest
from test_token_budget import GEOM, base_loss, make_records, small_cfg

REPO = Path(__file__).resolve().parents[1]


def _load_guard():
    spec = importlib.util.spec_from_file_location("p7_guard", REPO / "scripts/pretrain_guard.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


guard_mod = _load_guard()


def second_session_launch(recs) -> float:
    """A launch time just before the resumed session's start event."""
    ev = [r for r in recs if r.get("event") == "start"][1]
    return ev["time"] - 1.0


def make_guard(cfg, launch: float, ref: float | None = 1000.0):
    return guard_mod.Guard(cfg, GEOM["train_tokens"], ref, launch)


def test_good_resumed_session_passes(tmp_path):
    cfg, _ = small_cfg(tmp_path, 120)
    recs = make_records(cfg, 120)
    g = make_guard(cfg, second_session_launch(recs))
    assert g.update(recs) is None
    assert g.report["start_check"]["status"] == "pass"
    assert g.report["session_start_step"] == 80 and g.report["warnings"] == []


def test_waits_for_its_own_session(tmp_path):
    cfg, _ = small_cfg(tmp_path, 120)
    recs = make_records(cfg, 120)
    i = [n for n, r in enumerate(recs) if r.get("event") == "start"][1]
    g = make_guard(cfg, second_session_launch(recs))
    assert g.update(recs[:i]) is None  # only the old session so far: nothing judged
    assert g.report["start_check"] is None
    assert g.update(recs[: i + 1]) is None  # start event, no record yet: pending
    assert g.report["start_check"] is None


def test_a_start_just_before_launch_is_not_this_session(tmp_path):
    """Regression: a previous session that started seconds before launch must not be judged
    as this one (that skipped the resume checks in the CPU rehearsal)."""
    cfg, _ = small_cfg(tmp_path, 120)
    recs = make_records(cfg, 120)
    i = [n for n, r in enumerate(recs) if r.get("event") == "start"][1]
    first_start = recs[0]["time"]
    g = make_guard(cfg, first_start + 1.0)  # launched 1 s after session A's start
    assert g.update(recs[:i]) is None and g.report["start_check"] is None
    for r in recs[i:]:
        r["time"] = first_start + 2.0  # session B's records, after launch
    assert g.update(recs) is None
    assert g.report["start_check"]["status"] == "pass"
    assert "checks" in g.report["start_check"]  # a resume check, not a step-0 check


def test_kills_on_resume_discontinuity(tmp_path):
    cfg, _ = small_cfg(tmp_path, 120)
    recs = make_records(cfg, 120)
    ev = [r for r in recs if r.get("event") == "start"][1]
    ev["data_state"] = {"epoch": 0, "cursor": 0}
    g = make_guard(cfg, second_session_launch(recs))
    assert g.update(recs) == "resume continuity check failed"
    assert g.report["start_check"]["checks"]["data_state_matches"] is False


def test_kills_on_bad_step0_loss(tmp_path):
    cfg, _ = small_cfg(tmp_path, 120)
    recs = make_records(cfg, 120, resume_at=None, loss_fn=lambda k: 5.0 if k == 1 else base_loss(k))
    g = make_guard(cfg, 0.0)
    assert g.update(recs) == "step-0 loss check failed"


def test_kills_on_loss_scale_and_persistent_nan(tmp_path):
    cfg, _ = small_cfg(tmp_path, 120)
    recs = make_records(cfg, 120)
    launch = second_session_launch(recs)
    low = json.loads(json.dumps(recs))
    next(r for r in low if r.get("step") == 100 and "loss" in r)["loss_scale"] = 0.5
    assert "loss scale" in make_guard(cfg, launch).update(low)
    nan = make_records(
        cfg, 120, loss_fn=lambda k: float("nan") if 100 <= k <= 102 else base_loss(k)
    )
    assert "non-finite" in make_guard(cfg, launch).update(nan)
    two = make_records(
        cfg, 120, loss_fn=lambda k: float("nan") if 100 <= k <= 101 else base_loss(k)
    )
    assert make_guard(cfg, launch).update(two) is None  # 2 in a row is not persistent


def test_earlier_sessions_are_not_judged(tmp_path):
    cfg, _ = small_cfg(tmp_path, 120)
    recs = make_records(cfg, 120)
    next(r for r in recs if r.get("step") == 40 and "loss" in r)["loss_scale"] = 0.5
    assert make_guard(cfg, second_session_launch(recs)).update(recs) is None


def test_kills_on_unrecovered_spike(tmp_path):
    cfg, _ = small_cfg(tmp_path, 300)
    recs = make_records(
        cfg, 300, resume_at=None, loss_fn=lambda k: base_loss(k) + (1.0 if k >= 150 else 0.0)
    )
    g = make_guard(cfg, 0.0)
    train_upto = [r for r in recs if r.get("step", 0) <= 249 or r.get("event") == "start"]
    assert g.update(train_upto) is None  # not yet 100 steps after the spike
    reason = g.update(recs)
    assert reason.startswith("unrecovered spike at step 150") and "lr_peak x 0.7" in reason


def test_recovered_spike_and_warnings_do_not_kill(tmp_path):
    cfg, _ = small_cfg(tmp_path, 300)
    recs = make_records(
        cfg, 300, resume_at=None, loss_fn=lambda k: base_loss(k) + (1.0 if k == 150 else 0.0)
    )
    for r in recs:
        if "tok_per_s" in r:
            r["tok_per_s"] = 850.0  # 15% below the reference
        if "val_loss" in r and r["step"] == 60:
            r["val_loss"] = 9.0  # rises across epoch boundary 1
    g = make_guard(cfg, 0.0, ref=1000.0)
    assert g.update(recs) is None
    warnings = " | ".join(g.report["warnings"])
    assert "more than 10% below" in warnings and "epoch boundary 1" in warnings
    assert g.update(recs) is None and len(g.report["warnings"]) == 2  # warned once each


def test_resumed_session_throughput_uses_previous_session(tmp_path):
    cfg, _ = small_cfg(tmp_path, 160)
    recs = make_records(cfg, 160, resume_at=80)
    for r in recs:
        if "tok_per_s" in r and r["step"] > 80:
            r["tok_per_s"] = 880.0  # 12% below session A's 1000, but above the stale ref of 500
    g = make_guard(cfg, second_session_launch(recs), ref=500.0)
    assert g.update(recs) is None
    assert g.report["tok_s"]["reference"] == 1000.0
    assert any("more than 10% below" in w for w in g.report["warnings"])


# --------------------------------------------------------------------------- real processes

linux_only = pytest.mark.skipif(sys.platform == "win32", reason="the kill uses /proc and SIGKILL")

CHILD = textwrap.dedent("""
    import json, sys, time
    metrics, n_steps = sys.argv[1], int(sys.argv[2])
    step0_loss, sleep_s = float(sys.argv[3]), float(sys.argv[4])
    with open(metrics, "a") as f:
        f.write(json.dumps({"step": 0, "time": time.time(), "event": "start", "resumed_from": None,
                            "config_hash": "h", "world_size": 2, "total_steps": 100,
                            "tokens_per_step": 4096, "wandb_run_id": "r",
                            "data_state": {"epoch": 0, "cursor": 0}}) + "\\n")
        for k in range(1, n_steps + 1):
            loss = step0_loss if k == 1 else 8.0
            f.write(json.dumps({"step": k, "time": time.time(), "loss": loss,
                                "lr": 1e-4, "loss_scale": 65536.0, "skipped_steps": 0,
                                "tokens_seen": 4096 * k, "tok_per_s": 1000.0, "step_time_s": 4.0,
                                "epoch": 0.01 * k}) + "\\n")
            f.flush()
    time.sleep(sleep_s)
""")


def run_guard(tmp_path, step0_loss: float, sleep_s: float) -> tuple[int, dict, float]:
    _, cfg_path = small_cfg(tmp_path, 100)
    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps({"splits": {"train": {"n_tokens": GEOM["train_tokens"]}}}))
    child = tmp_path / "child.py"
    child.write_text(CHILD, encoding="utf-8")
    metrics, report = tmp_path / "metrics.jsonl", tmp_path / "guard.json"
    t0 = time.time()
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts/pretrain_guard.py"),
            "--metrics",
            str(metrics),
            "--config",
            str(cfg_path),
            "--data-meta",
            str(meta),
            "--report",
            str(report),
            "--poll-s",
            "0.2",
            "--",
            sys.executable,
            str(child),
            str(metrics),
            "5",
            str(step0_loss),
            str(sleep_s),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    return proc.returncode, json.loads(report.read_text()), time.time() - t0


@linux_only
def test_guard_kills_a_bad_run_quickly(tmp_path):
    rc, report, secs = run_guard(tmp_path, step0_loss=5.0, sleep_s=60)
    assert rc == guard_mod.KILLED_RC
    assert report["killed"] is True and report["kill_reason"] == "step-0 loss check failed"
    assert secs < 30  # killed, did not sleep 60 s


@linux_only
def test_guard_passes_a_good_run_through(tmp_path):
    rc, report, _ = run_guard(tmp_path, step0_loss=9.0, sleep_s=0.5)
    assert rc == 0
    assert report["killed"] is False and report["start_check"]["status"] == "pass"
