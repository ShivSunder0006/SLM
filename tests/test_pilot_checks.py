"""benchmarks/pilot_checks.py on synthetic logs (pure Python)."""

from __future__ import annotations

import json
import math

from bench_helpers import load_bench

from edgelm.training.lr_schedule import lr_at

pc = load_bench("pilot_checks")

LN_V = math.log(8192)


def _train(step, loss, lr=1e-3, skipped=0, scale=65536.0, **kw):
    return {
        "step": step,
        "loss": loss,
        "lr": lr,
        "skipped_steps": skipped,
        "loss_scale": scale,
        **kw,
    }


def test_ema_and_spike():
    assert pc.ema_series([1.0, 3.0], alpha=0.5) == [1.0, 2.0]
    spike, at = pc.max_spike([5.0, 5.0, 5.0, 5.6, 5.0])
    assert at == 3 and math.isclose(spike, 0.6)


def test_skip_rate():
    recs = [_train(s, 1.0, skipped=(3 if s <= 50 else 3 + (s > 80))) for s in range(1, 151)]
    assert math.isclose(pc.skip_rate(recs), 1 / 100)


def test_train_records_keeps_last_per_step():
    recs = [_train(1, 9.0), {"step": 1, "event": "start"}, _train(2, 8.0), _train(2, 7.5)]
    assert [r["loss"] for r in pc.train_records(recs)] == [9.0, 7.5]


def test_check_overfit():
    recs = [{"step": 0, "event": "start", "amp": "fp16"}]
    recs += [_train(s, 9.0 if s < 90 else 0.05) for s in range(1, 301)]
    out = pc.check_overfit(recs)
    assert out["status"] == "pass" and out["first_step_below_target"] == 90
    recs[0]["amp"] = "fp32"
    assert pc.check_overfit(recs)["status"] == "fail"  # must be the FP16 path
    assert pc.check_overfit(None)["status"] == "not run"


def test_check_pilot():
    recs = [_train(s, LN_V - 0.001 * s) for s in range(1, 3052)]
    recs.append({"step": 3051, "val_loss": 2.1})
    out = pc.check_pilot(recs, 8192, 5.8305)
    assert out["status"] == "pass" and out["step0_ok"] and out["final_val_below_entropy"]
    recs[1500] = _train(1501, LN_V - 1.5 + 0.6)  # 0.6 nat above the EMA (~LN_V - 1.5)
    assert pc.check_pilot(recs, 8192, 5.8305)["spike_ok"] is False
    bad = [_train(1, LN_V + 0.5)] + recs[1:]
    assert pc.check_pilot(bad, 8192, 5.8305)["step0_ok"] is False


def _resume_logs(first_post_loss=6.0, lr_shift=0.0, run_id="abc12345", cursor=128000):
    cfg = {"warmup_steps": 100, "lr_peak": 1e-3, "lr_min": 1e-4}
    total = 3051
    lr = lambda k: lr_at(k - 1, 100, total, 1e-3, 1e-4)  # noqa: E731
    start0 = {
        "step": 0,
        "event": "start",
        "resumed_from": None,
        "wandb_run_id": run_id,
        "data_state": {"epoch": 0, "cursor": 0},
        "total_steps": total,
    }
    prekill = [start0] + [_train(s, 6.0, lr=lr(s)) for s in range(1, 1101)]
    resume = {
        "step": 1000,
        "event": "start",
        "resumed_from": "step_1000",
        "wandb_run_id": run_id,
        "data_state": {"epoch": 0, "cursor": cursor},
        "total_steps": total,
    }
    final = [start0] + [_train(s, 6.0, lr=lr(s)) for s in range(1, 1001)] + [resume]
    final += [_train(1001, first_post_loss, lr=lr(1001) + lr_shift)]
    final += [_train(s, 6.0, lr=lr(s)) for s in range(1002, 1201)]
    kill = {
        "killed": True,
        "step_at_kill": 1100,
        "latest_complete_step_after_kill": 1000,
        "checkpoint_meta": {
            "step": 1000,
            "wandb_run_id": "abc12345",
            "data_state": {"epoch": 0, "cursor": 128000},
        },
    }
    return final, prekill, kill, cfg


def test_check_resume_pass():
    out = pc.check_resume(*_resume_logs())
    assert out["status"] == "pass", out["checks"]
    assert out["resumed_from_step"] == 1000 and out["replayed_steps"] == 100
    assert out["replayed_max_abs_loss_diff"] == 0.0
    assert out["lr_logged"] == out["lr_expected"] == lr_at(1000, 100, 3051, 1e-3, 1e-4)


def test_check_resume_detects_each_failure():
    assert not pc.check_resume(*_resume_logs(first_post_loss=6.2))["checks"][
        "first_loss_within_tol"
    ]
    assert not pc.check_resume(*_resume_logs(lr_shift=1e-6))["checks"]["lr_matches_schedule"]
    assert not pc.check_resume(*_resume_logs(run_id="zzz"))["checks"]["wandb_run_id_unchanged"]
    assert not pc.check_resume(*_resume_logs(cursor=0))["checks"]["data_cursor_matches"]
    final, prekill, kill, cfg = _resume_logs()
    kill["latest_complete_step_after_kill"] = 500
    assert not pc.check_resume(final, prekill, kill, cfg)["checks"]["resumed_from_last_complete"]
    assert pc.check_resume(final, prekill, {"killed": False}, cfg)["status"] == "not run"


def test_check_smoke():
    recs = [_train(s, 9.0 - 0.02 * s) for s in range(1, 101)]
    recs += [
        {"step": 100, "event": "checkpoint", "ckpt_save_s": 4.2},
        {"step": 100, "event": "hub", "upload_seconds": {"step_100": 61.0}, "n_errors": 0},
    ]
    out = pc.check_smoke(recs)
    assert out["status"] == "pass" and out["upload_seconds"] == {"step_100": 61.0}
    assert out["ckpt_save_s"] == [4.2]
    nan = [_train(1, float("nan"))] + recs[1:]
    assert pc.check_smoke(nan)["status"] == "fail"
    no_upload = [r for r in recs if r.get("event") != "hub"]
    assert pc.check_smoke(no_upload)["status"] == "fail"


def test_check_sweep_coverage():
    keys = [
        f"edgelm_100m|world={w}|micro_bs={m}|compile={c}"
        for w in (1, 2)
        for c in ("off", "on")
        for m in (8, 16, 32, 64)
    ]
    points = {k: {"status": "oom"} for k in keys}
    chosen = keys[-3]
    points[chosen] = {"status": "ok", "max_mem_reserved_gb": 12.0, "tok_per_s": 5.0}
    out = pc.check_sweep({"points": points}, "edgelm_100m", chosen)
    assert out["status"] == "pass" and out["n_points"] == 16
    del points[keys[0]]
    assert pc.check_sweep({"points": points}, "edgelm_100m", chosen)["missing"] == [keys[0]]


def test_cli_writes_summary(tmp_path, configs_dir):
    final, prekill, kill, _ = _resume_logs()
    (tmp_path / "pilot.jsonl").write_text("\n".join(json.dumps(r) for r in final))
    (tmp_path / "prekill.jsonl").write_text("\n".join(json.dumps(r) for r in prekill))
    (tmp_path / "kill.json").write_text(json.dumps(kill))
    out = tmp_path / "summary.json"
    cfg = configs_dir / "pilot_10m.yaml"  # warmup 100, lr 1e-3 -> 1e-4, as in _resume_logs
    rc = pc.main(
        [
            "--config",
            str(cfg),
            "--pilot",
            str(tmp_path / "pilot.jsonl"),
            "--prekill",
            str(tmp_path / "prekill.jsonl"),
            "--kill-report",
            str(tmp_path / "kill.json"),
            "--out",
            str(out),
        ]  # fmt: skip
    )
    summary = json.loads(out.read_text())
    assert rc == 0
    assert summary["P5-AC3_kill_resume"]["checks"]["lr_matches_schedule"] is True
    assert summary["P5-AC5_100m_smoke"]["status"] == "not run"
    assert summary["P5-AC6_gpu_hours"].startswith("manual")
