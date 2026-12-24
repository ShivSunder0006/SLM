"""Single-process Trainer behaviour: metrics schema (P4-AC10), resume guards (P4-AC8),
checkpoint cadence, best tracking and stop conditions."""

from __future__ import annotations

import dataclasses
import json

import pytest

torch = pytest.importorskip("torch")

from train_helpers import param_checksum, tiny_exp_cfg  # noqa: E402

from edgelm.training.checkpoint import (  # noqa: E402
    ConfigMismatchError,
    find_latest_complete,
    list_complete,
    read_ckpt_meta,
)
from edgelm.training.distributed import DistInfo  # noqa: E402
from edgelm.training.trainer import REQUIRED_TRAIN_METRICS, Trainer  # noqa: E402

DIST = DistInfo(rank=0, local_rank=0, world_size=1, device=torch.device("cpu"), is_main=True)
TPS = 2 * 32  # tokens per step: micro 2 x seq 32, world 1, accum 1


def _trainer(cfg, **kw):
    kw.setdefault("use_wandb", False)
    kw.setdefault("verbose", False)
    return Trainer(cfg, DIST, **kw)


def _records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_metrics_jsonl_has_required_keys(tiny_data, tmp_path):
    cfg = tiny_exp_cfg(
        tiny_data, tmp_path / "ckpt", total_tokens=TPS * 6, eval_every=3, ckpt_every=4
    )
    _trainer(cfg).train()
    recs = _records(tmp_path / "ckpt" / "metrics.jsonl")
    train_recs = [r for r in recs if "loss" in r]
    assert [r["step"] for r in train_recs] == [1, 2, 3, 4, 5, 6]  # log_every = 1
    for r in train_recs:
        missing = set(REQUIRED_TRAIN_METRICS) - set(r)
        assert not missing, missing
        assert r["tokens_seen"] == r["step"] * TPS and r["tok_per_s"] > 0
        assert r["loss_scale"] == 1.0 and r["skipped_steps"] == 0  # scaler off in FP32
    val_steps = [r["step"] for r in recs if "val_loss" in r]
    assert val_steps == [3, 4, 6]  # eval_every 3, plus an eval for every checkpoint
    events = [r["event"] for r in recs if "event" in r]
    assert events[0] == "start" and events[-1] == "stop"
    assert [r["ckpt"] for r in recs if r.get("event") == "checkpoint"] == ["step_4", "step_6"]
    assert all(r["ckpt_save_s"] > 0 for r in recs if r.get("event") == "checkpoint")
    start = next(r for r in recs if r.get("event") == "start")
    assert start["data_state"] == {"epoch": 0, "cursor": 0} and start["wandb_run_id"]


def test_resume_start_event_shows_restored_state(tiny_data, tmp_path):
    cfg = tiny_exp_cfg(tiny_data, tmp_path / "ckpt", total_tokens=TPS * 6)
    _trainer(cfg, stop_after_steps=3).train()
    meta = read_ckpt_meta(find_latest_complete(tmp_path / "ckpt"))
    assert meta["data_state"] == {"epoch": 0, "cursor": 3 * 2}
    _trainer(cfg).train()
    starts = [r for r in _records(tmp_path / "ckpt" / "metrics.jsonl") if r.get("event") == "start"]
    assert len(starts) == 2
    assert starts[1]["resumed_from"] == "step_3"
    assert starts[1]["data_state"] == meta["data_state"]
    assert starts[1]["wandb_run_id"] == starts[0]["wandb_run_id"] == meta["wandb_run_id"]


def test_checkpoint_meta_and_best(tiny_data, tmp_path):
    cfg = tiny_exp_cfg(
        tiny_data, tmp_path / "ckpt", total_tokens=TPS * 9, ckpt_every=3, keep_local_ckpts=1
    )
    summary = _trainer(cfg).train()
    assert summary["stop_reason"] == "done" and summary["step"] == 9
    latest = find_latest_complete(tmp_path / "ckpt")
    meta = read_ckpt_meta(latest)
    assert latest.name == "step_9" and meta["tokens_seen"] == 9 * TPS
    assert meta["val_loss"] is not None and summary["best_val"] is not None
    kept = {p.name for p in list_complete(tmp_path / "ckpt")}
    best = [p for p in list_complete(tmp_path / "ckpt") if read_ckpt_meta(p)["is_best"]]
    assert "step_9" in kept and best  # the best checkpoint is protected from pruning
    assert (latest / "metrics.jsonl").is_file()


def test_resume_config_hash_mismatch_is_hard_error(tiny_data, tmp_path):
    cfg = tiny_exp_cfg(tiny_data, tmp_path / "ckpt", total_tokens=TPS * 6)
    _trainer(cfg, stop_after_steps=2).train()
    changed = dataclasses.replace(cfg, train=dataclasses.replace(cfg.train, lr_peak=1e-2))
    with pytest.raises(ConfigMismatchError, match="config hash"):
        _trainer(changed)
    t = _trainer(changed, allow_config_change=True)
    assert t.state.step == 2 and t.config_changes and "config hash" in t.config_changes[0]
    t.train()
    start = [r for r in _records(tmp_path / "ckpt" / "metrics.jsonl") if r.get("event") == "start"]
    assert start[-1]["config_changes"]  # the change is logged


def test_resume_none_refuses_existing_checkpoints(tiny_data, tmp_path):
    cfg = tiny_exp_cfg(tiny_data, tmp_path / "ckpt", total_tokens=TPS * 4)
    _trainer(cfg, stop_after_steps=1).train()
    with pytest.raises(FileExistsError, match="already holds"):
        _trainer(cfg, resume="none")


def test_resume_explicit_path_and_metrics_truncated(tiny_data, tmp_path):
    cfg = tiny_exp_cfg(tiny_data, tmp_path / "ckpt", total_tokens=TPS * 8, ckpt_every=3)
    t1 = _trainer(cfg, stop_after_steps=5)
    t1.train()  # checkpoints at 3 and 5
    t2 = _trainer(cfg, resume=str(tmp_path / "ckpt" / "step_3"))
    assert t2.state.step == 3 and t2.stream.state_dict()["cursor"] == 3 * 2
    steps = [r["step"] for r in _records(tmp_path / "ckpt" / "metrics.jsonl")]
    assert max(steps) == 3  # records of steps 4-5 (about to be re-run) were dropped
    t2.train()
    assert t2.state.step == 8


def test_single_process_resume_matches_straight_run(tiny_data, tmp_path):
    def cfg_for(name):
        return tiny_exp_cfg(tiny_data, tmp_path / name, total_tokens=TPS * 8, eval_every=2)

    straight = _trainer(cfg_for("a"))
    straight.train()
    first = _trainer(cfg_for("b"), stop_after_steps=3)
    first.train()
    second = _trainer(cfg_for("b"))
    second.train()
    assert first.loss_history + second.loss_history == straight.loss_history
    assert param_checksum(second.model) == param_checksum(straight.model)


def test_time_limit_stops_gracefully(tiny_data, tmp_path):
    cfg = tiny_exp_cfg(tiny_data, tmp_path / "ckpt", total_tokens=TPS * 50, max_session_hours=1e-12)
    summary = _trainer(cfg).train()
    assert summary["stop_reason"] == "max_session_hours" and summary["step"] == 0
    assert summary["last_ckpt"] is None  # nothing new to save


def test_bad_step_budget_raises(tiny_data, tmp_path):
    with pytest.raises(ValueError, match="less than one step"):
        _trainer(tiny_exp_cfg(tiny_data, tmp_path / "c", total_tokens=TPS - 1))
    with pytest.raises(ValueError, match="warmup_steps"):
        _trainer(tiny_exp_cfg(tiny_data, tmp_path / "c", total_tokens=TPS * 2, warmup_steps=2))


def test_fp16_on_cpu_falls_back_to_fp32(tiny_data, tmp_path):
    cfg = tiny_exp_cfg(tiny_data, tmp_path / "ckpt", total_tokens=TPS * 4, amp_dtype="fp16")
    with pytest.warns(UserWarning, match="needs CUDA"):
        t = _trainer(cfg)
    assert not t.amp_enabled and not t.scaler.is_enabled()
