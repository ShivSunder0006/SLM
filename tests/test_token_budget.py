"""Phase 7: token budget, frozen config, pretrain summary and notebook (no torch, no network)."""

from __future__ import annotations

import importlib.util
import json
import math
import re
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from edgelm.training.lr_schedule import lr_at
from edgelm.utils.config import config_hash, load_config

REPO = Path(__file__).resolve().parents[1]


def _load(name: str):
    path = REPO / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"p7_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


budget = _load("compute_token_budget")
sp = _load("summarize_pretrain")


# --------------------------------------------------------------------------- budget


def test_budget_capped_by_epochs():
    b = budget.token_budget(
        train_tokens=1_000_000,
        tok_per_s=1e6,
        tokens_per_step=4096,
        effective_hours=16.5,
        safety=0.85,
        max_epochs=4,
    )
    assert b["binding_cap"] == "epochs"
    assert b["total_tokens"] == (4_000_000 // 4096) * 4096
    assert b["total_tokens"] <= 4 * 1_000_000


def test_budget_capped_by_time():
    b = budget.token_budget(
        train_tokens=10**12,
        tok_per_s=1000.0,
        tokens_per_step=4096,
        effective_hours=2.0,
        safety=0.5,
        max_epochs=4,
    )
    assert b["binding_cap"] == "time"
    assert b["time_cap_tokens"] == math.floor(0.5 * 1000.0 * 2.0 * 3600)
    assert b["total_tokens"] == (3_600_000 // 4096) * 4096


def test_rounds_to_whole_steps():
    b = budget.token_budget(
        train_tokens=1_234_567,
        tok_per_s=1e9,
        tokens_per_step=262_144,
        effective_hours=16.5,
        safety=0.85,
        max_epochs=3,
    )
    assert b["total_tokens"] % 262_144 == 0
    assert b["total_steps"] * 262_144 == b["total_tokens"]
    assert 0 <= 3 * 1_234_567 - b["total_tokens"] < 262_144


def test_yaml_line_edit_preserves_other_lines():
    text = (REPO / "configs/edgelm_100m.yaml").read_bytes().decode("utf-8")
    new = budget.write_total_tokens(text, 123_456_789)
    old_lines, new_lines = text.splitlines(keepends=True), new.splitlines(keepends=True)
    assert len(old_lines) == len(new_lines)
    changed = [i for i, (a, b) in enumerate(zip(old_lines, new_lines, strict=True)) if a != b]
    assert len(changed) == 1
    assert re.match(r"^  total_tokens: 123456789  # ", new_lines[changed[0]])
    assert new_lines[changed[0]].endswith(old_lines[changed[0]][-1])  # line ending kept


def test_yaml_line_edit_keeps_crlf_and_needs_one_line():
    text = "model:\r\n  d_model: 8\r\ntrain:\r\n  total_tokens: 5  # old\r\n  seed: 1\r\n"
    new = budget.write_total_tokens(text, 42, comment="c")
    assert new == "model:\r\n  d_model: 8\r\ntrain:\r\n  total_tokens: 42  # c\r\n  seed: 1\r\n"
    with pytest.raises(ValueError):
        budget.write_total_tokens("train:\n  seed: 1\n", 42)
    with pytest.raises(ValueError):  # not under train:
        budget.write_total_tokens("data:\n  total_tokens: 1\ntrain:\n  seed: 1\n", 42)


def test_pick_throughput_needs_exactly_one_point():
    sweep = {
        "points": {
            "a": {
                "status": "ok",
                "world": 2,
                "micro_bs": 16,
                "grad_accum": 16,
                "compile": True,
                "tok_per_s": 1.0,
            },
            "b": {"status": "oom", "world": 2, "micro_bs": 32, "grad_accum": 8, "compile": True},
            "c": {"status": "ok", "world": 1, "micro_bs": 16, "grad_accum": 32, "compile": True},
        }
    }
    assert budget.pick_throughput(sweep, 16, 16, True)[0] == "a"
    with pytest.raises(ValueError):
        budget.pick_throughput(sweep, 32, 8, True)  # only an oom point
    with pytest.raises(ValueError):
        budget.pick_throughput(sweep, 16, 16, False)


def test_session_plan_covers_all_steps():
    plan = budget.session_plan(8170, 262_144, 45_000.0, 8.6)
    assert plan[0]["start_step"] == 0 and plan[-1]["end_step"] == 8170
    assert all(a["end_step"] == b["start_step"] for a, b in zip(plan, plan[1:], strict=False))
    assert [p["session"] for p in plan] == ["A", "B"]


def test_frozen_config_matches_measured_budget():
    """The committed total_tokens is the script's output for the committed Phase 2/5 results."""
    cfg = load_config(REPO / "configs/edgelm_100m.yaml")
    sweep = json.loads((REPO / "benchmarks/results/throughput_t4x2.json").read_text("utf-8"))
    meta = json.loads((REPO / "benchmarks/results/phase2_full_meta.json").read_text("utf-8"))
    t = cfg.train
    _, point = budget.pick_throughput(sweep, t.micro_batch_size, t.grad_accum_steps, t.compile)
    tps = t.micro_batch_size * t.grad_accum_steps * 2 * cfg.data.seq_len
    b = budget.token_budget(
        budget.train_tokens_from_meta(meta), point["tok_per_s"], tps, 16.5, 0.85, 4
    )
    assert tps == 262_144
    assert t.total_tokens == b["total_tokens"] == 2_141_716_480
    assert b["total_steps"] == 8170 and b["binding_cap"] == "epochs"
    assert cfg.log.log_every == 1
    assert (t.lr_peak, cfg.model.n_kv_heads, cfg.model.tie_embeddings) == (6e-4, 4, True)


def test_training_log_records_the_frozen_hash():
    cfg = load_config(REPO / "configs/edgelm_100m.yaml")
    assert config_hash(cfg) in (REPO / "docs/training_log.md").read_text(encoding="utf-8")


def test_cli_write_updates_only_total_tokens(tmp_path, capsys):
    cfg_path = tmp_path / "cfg.yaml"
    shutil.copy(REPO / "configs/edgelm_100m.yaml", cfg_path)
    text = cfg_path.read_text(encoding="utf-8").replace(
        "total_tokens: 2141716480", "total_tokens: 1000000000"
    )
    cfg_path.write_text(text, encoding="utf-8")
    rc = budget.main(
        [
            "--throughput-json",
            str(REPO / "benchmarks/results/throughput_t4x2.json"),
            "--config",
            str(cfg_path),
            "--data-meta",
            str(REPO / "benchmarks/results/phase2_full_meta.json"),
            "--write",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    new_cfg = load_config(cfg_path)
    assert new_cfg.train.total_tokens == 2_141_716_480
    assert f"config_hash={config_hash(new_cfg)}" in out


# --------------------------------------------------------------------------- synthetic metrics

GEOM = {
    "train_tokens": 400 * 512 + 1,
    "seq_len": 512,
    "micro_batch_size": 2,
    "world_size": 2,
    "grad_accum": 2,
}  # 400 chunks, block 4 -> 100 micro-steps = 50 steps per epoch
TOKENS_PER_STEP = 2 * 2 * 2 * 512
CHUNKS_PER_EPOCH = 400


def small_cfg(tmp_path: Path, total_steps: int, warmup: int = 10):
    """The 100M config with a small batch layout, written to a file the CLIs can load."""
    d = yaml.safe_load((REPO / "configs/edgelm_100m.yaml").read_text(encoding="utf-8"))
    d["train"].update(
        micro_batch_size=2,
        grad_accum_steps=2,
        warmup_steps=warmup,
        total_tokens=total_steps * TOKENS_PER_STEP,
        eval_every=10,
    )
    d["log"]["log_every"] = 1
    p = tmp_path / "small.yaml"
    p.write_text(yaml.safe_dump(d), encoding="utf-8")
    return load_config(p), p


def base_loss(k: int) -> float:
    return 2.0 + 7.01 * math.exp(-(k - 1) / 10)


def make_records(
    cfg, total: int, resume_at: int | None = 80, loss_fn=base_loss, run_id: str = "run1"
) -> list[dict[str, Any]]:
    t = cfg.train
    recs: list[dict[str, Any]] = []
    clock = [1000.0]

    def tick() -> float:
        clock[0] += 4.096
        return clock[0]

    def start(step: int, resumed: str | None) -> None:
        recs.append(
            {
                "step": step,
                "time": tick(),
                "event": "start",
                "resumed_from": resumed,
                "config_hash": "h",
                "config_changes": [],
                "world_size": 2,
                "total_steps": total,
                "tokens_per_step": TOKENS_PER_STEP,
                "n_params": 1,
                "amp": "fp16",
                "overfit_one_batch": False,
                "wandb_run_id": run_id,
                "data_state": sp.expected_data_state(step, **GEOM),
            }
        )

    def train(k: int) -> None:
        ds = sp.expected_data_state(k, **GEOM)
        recs.append(
            {
                "step": k,
                "time": tick(),
                "loss": loss_fn(k),
                "lr": lr_at(k - 1, t.warmup_steps, total, t.lr_peak, t.lr_min),
                "grad_norm": 1.0,
                "loss_scale": 65536.0,
                "skipped_steps": 0,
                "tokens_seen": k * TOKENS_PER_STEP,
                "tok_per_s": 1000.0,
                "step_time_s": TOKENS_PER_STEP / 1000.0,
                "mfu": 0.2,
                "max_mem_gb": 1.0,
                "epoch": ds["epoch"] + ds["cursor"] / CHUNKS_PER_EPOCH,
            }
        )
        if k % 10 == 0:
            recs.append({"step": k, "time": tick(), "val_loss": loss_fn(k) + 0.05})

    end1 = resume_at if resume_at else total
    start(0, None)
    for k in range(1, end1 + 1):
        train(k)
    recs.append({"step": end1, "time": tick(), "event": "checkpoint", "ckpt": f"step_{end1}"})
    recs.append(
        {"step": end1, "time": tick(), "event": "stop", "reason": "time" if resume_at else "done"}
    )
    if resume_at:
        start(resume_at, f"step_{resume_at}")
        for k in range(resume_at + 1, total + 1):
            train(k)
        recs.append({"step": total, "time": tick(), "event": "stop", "reason": "done"})
    return recs


def write_jsonl(path: Path, recs: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    return path


TRAINING_LOG = """
# log

| Session | Start UTC | End UTC | Start step | End step | Tokens | GPU-h | Incidents |
|---|---|---|---|---|---|---|---|
| A | x | x | 0 | 80 | 1 | 9:01 | none |
| B | x | x | 80 | 120 | 1 | 5.0 | session died at step 100 |

text after the table
"""


def test_summary_from_fixture_metrics(tmp_path):
    cfg, cfg_path = small_cfg(tmp_path, 120)
    metrics = write_jsonl(tmp_path / "metrics.jsonl", make_records(cfg, 120))
    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps({"splits": {"train": {"n_tokens": GEOM["train_tokens"]}}}))
    log = tmp_path / "training_log.md"
    log.write_text(TRAINING_LOG, encoding="utf-8")
    full_val = tmp_path / "val_full.json"
    full_val.write_text(json.dumps({"val_loss": 2.1, "n_chunks_scored": 10}))
    samples = tmp_path / "samples.json"
    samples.write_text(json.dumps({"step": 120, "samples": [{}] * 10}))
    verify = tmp_path / "verify.json"
    verify.write_text(json.dumps({"ok": True, "step": 120, "errors": [], "path": "x"}))
    out = tmp_path / "summary.json"
    rc = sp.main(
        [
            "--metrics",
            str(metrics),
            "--config",
            str(cfg_path),
            "--data-meta",
            str(meta),
            "--training-log",
            str(log),
            "--full-val",
            str(full_val),
            "--samples",
            str(samples),
            "--verify",
            str(verify),
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    s = json.loads(out.read_text())
    assert s["tokens"] == 120 * TOKENS_PER_STEP and s["steps"] == 120
    assert s["epochs"] == pytest.approx(120 * TOKENS_PER_STEP / GEOM["train_tokens"])
    assert s["gpu_hours"] == pytest.approx(9 + 1 / 60 + 5.0)
    assert s["mean_tok_s"] == pytest.approx(1000.0)
    assert s["n_resumes"] == 1 and s["resume_checks"][0]["status"] == "pass"
    assert s["incidents"] == ["B: session died at step 100"]
    assert s["best_step"] == 120 and s["final_val_step"] == 120
    assert [b["boundary"] for b in s["epoch_boundaries"]] == [1, 2]
    assert s["val_end_of_epoch"]["1"] == pytest.approx(base_loss(50) + 0.05)
    assert s["n_samples"] == 10 and s["skipped_steps"] == 0
    assert [s["sessions"][i]["stop_reason"] for i in (0, 1)] == ["time", "done"]
    assert {k: v["status"] for k, v in s["acceptance"].items()} == {
        "P7-AC1": "pass",
        "P7-AC2": "pass",
        "P7-AC3": "pass",
        "P7-AC4": "pass",
        "P7-AC5": "pass",
        "P7-AC6": "pass",
    }


def test_summary_pending_without_gpu_hours_and_verify(tmp_path):
    cfg, _ = small_cfg(tmp_path, 120)
    log = TRAINING_LOG.replace("| 9:01 |", "| [TO MEASURE] |")
    s = sp.summarize(make_records(cfg, 120), cfg, GEOM["train_tokens"], sp.parse_training_log(log))
    assert s["gpu_hours"] is None
    acc = s["acceptance"]
    assert acc["P7-AC1"]["status"] == "pending"  # no verify report
    assert acc["P7-AC5"]["status"] == "pending" and acc["P7-AC6"]["status"] == "fail"


@pytest.mark.parametrize(
    "tamper,check",
    [
        (lambda ev, first: ev.update(resumed_from="step_60"), "resumed_from_checkpoint_step"),
        (lambda ev, first: first.update(lr=first["lr"] * 1.01), "lr_matches_schedule"),
        (lambda ev, first: ev.update(wandb_run_id="other"), "wandb_run_id_unchanged"),
        (lambda ev, first: ev.update(data_state={"epoch": 1, "cursor": 0}), "data_state_matches"),
        (lambda ev, first: first.update(loss=first["loss"] + 0.1), "loss_within_tol"),
        (lambda ev, first: first.update(step=82), "first_step_continues"),
    ],
)
def test_resume_check_catches_each_discontinuity(tmp_path, tamper, check):
    cfg, _ = small_cfg(tmp_path, 120)
    recs = make_records(cfg, 120)
    starts = sp.start_events(recs)
    i = starts[1][0]
    first = next(r for r in recs[i + 1 :] if "loss" in r)
    tamper(recs[i], first)
    train_cfg = {"warmup_steps": 10, "lr_peak": cfg.train.lr_peak, "lr_min": cfg.train.lr_min}
    res = sp.resume_check(recs, 1, train_cfg, 1, GEOM)
    assert res["status"] == "fail"
    assert res["checks"][check] is False
    assert sum(not v for v in res["checks"].values()) >= 1


def test_resume_check_pending_before_first_record(tmp_path):
    cfg, _ = small_cfg(tmp_path, 120)
    recs = make_records(cfg, 120)
    i = sp.start_events(recs)[1][0]
    train_cfg = {"warmup_steps": 10, "lr_peak": cfg.train.lr_peak, "lr_min": cfg.train.lr_min}
    assert sp.resume_check(recs[: i + 1], 1, train_cfg, 1, GEOM)["status"] == "pending"


def test_expected_data_state_wraps_lazily():
    # 100 micro-steps per epoch, accum 2: step 50 ends epoch 0 exactly, step 51 is in epoch 1
    assert sp.expected_data_state(0, **GEOM) == {"epoch": 0, "cursor": 0}
    assert sp.expected_data_state(1, **GEOM) == {"epoch": 0, "cursor": 8}
    assert sp.expected_data_state(50, **GEOM) == {"epoch": 0, "cursor": 400}
    assert sp.expected_data_state(51, **GEOM) == {"epoch": 1, "cursor": 8}


def test_expected_data_state_matches_packed_stream():
    torch = pytest.importorskip("torch")  # noqa: F841
    import numpy as np

    from edgelm.data.loader import PackedDataStream

    tokens = (np.arange(GEOM["train_tokens"]) % 97).astype(np.uint16)
    stream = PackedDataStream(tokens, 512, 2, rank=0, world_size=2, seed=1)
    for step in range(0, 130):
        assert stream.state_dict() == sp.expected_data_state(step, **GEOM), step
        for _ in range(GEOM["grad_accum"]):
            stream.next_batch()


def test_spikes_recovered_and_unrecovered(tmp_path):
    cfg, _ = small_cfg(tmp_path, 300)
    blip = make_records(
        cfg, 300, resume_at=None, loss_fn=lambda k: base_loss(k) + (1.0 if k == 150 else 0.0)
    )
    s = sp.spikes(sp.train_records(blip), 10, final=True)
    assert [(x["step"], x["recovered"]) for x in s] == [(150, True)]
    stuck = make_records(
        cfg, 300, resume_at=None, loss_fn=lambda k: base_loss(k) + (1.0 if k >= 150 else 0.0)
    )
    s = sp.spikes(sp.train_records(stuck), 10, final=True)
    assert s[0]["step"] == 150 and s[0]["recovered"] is False
    early = sp.spikes(sp.train_records(stuck)[:200], 10)  # judged only at step >= 250
    assert early[0]["recovered"] is None
    summary = sp.summarize(stuck, cfg, GEOM["train_tokens"])
    assert summary["acceptance"]["P7-AC3"]["status"] == "fail"


def test_epoch_boundary_rise_triggers_early_stop_rule(tmp_path):
    cfg, _ = small_cfg(tmp_path, 120)
    recs = make_records(cfg, 120)
    for r in recs:
        if "val_loss" in r and r["step"] == 60:  # first eval of epoch 1 (epoch 1.2)
            r["val_loss"] = 5.0
    s = sp.summarize(recs, cfg, GEOM["train_tokens"])
    b1 = s["epoch_boundaries"][0]
    assert (b1["val_step_before"], b1["val_step_after"], b1["rose"]) == (50, 60, True)
    assert s["early_stop_rule_triggered"] is True
    assert s["acceptance"]["P7-AC4"]["status"] == "pass"


def test_skipped_fraction_threshold(tmp_path):
    cfg, _ = small_cfg(tmp_path, 300)
    recs = make_records(cfg, 300, resume_at=None)
    for r in recs:
        if "skipped_steps" in r and r["step"] > 100:
            r["skipped_steps"] = 2  # 2 of 290 after warmup = 0.69%
    s = sp.summarize(recs, cfg, GEOM["train_tokens"])
    assert s["skipped_after_warmup"]["fraction"] == pytest.approx(2 / 290)
    assert s["acceptance"]["P7-AC3"]["status"] == "fail"


def test_parse_training_log_formats():
    rows = sp.parse_training_log(TRAINING_LOG)
    assert [r["session"] for r in rows] == ["A", "B"]
    assert rows[0]["gpu_hours"] == pytest.approx(9 + 1 / 60) and rows[1]["gpu_hours"] == 5.0
    # The real log, filled in after the Phase 7 sessions (Kaggle runtimes 8:38 and 5:38).
    filled = (REPO / "docs/training_log.md").read_text(encoding="utf-8")
    rows = sp.parse_training_log(filled)
    assert [r["session"] for r in rows] == ["A", "B"]
    assert [r["gpu_hours"] for r in rows] == pytest.approx([8 + 38 / 60, 5 + 38 / 60])
    assert [i.split(":")[0] for i in sp.incidents_from_log(rows)] == ["B"]
    assert "[TO MEASURE]" not in filled


# --------------------------------------------------------------------------- notebook, hygiene


def _nb_sources() -> list[tuple[str, str]]:
    nb = json.loads((REPO / "notebooks/kaggle/03_pretrain.ipynb").read_text(encoding="utf-8"))
    return [
        (c["cell_type"], c["source"] if isinstance(c["source"], str) else "".join(c["source"]))
        for c in nb["cells"]
    ]


def test_notebook_follows_the_playbook():
    cells = _nb_sources()
    code = "\n".join(s for t, s in cells if t == "code")
    marks = "\n".join(s for t, s in cells if t == "markdown")
    for needle in (
        'EDGELM_REF = "pretrain-v1"',
        "pip install -q -e . --no-deps",
        "scripts/verify_shards.py",
        "scripts/fetch_checkpoint.py",
        "scripts/preflight.py",
        "torchrun --standalone --nproc_per_node=2 scripts/train.py",
        "--max-session-hours 8.6",
        "scripts/pretrain_guard.py",
        "--expect-step-ge",
        "scripts/eval_val_loss.py",
        "scripts/generate_samples.py",
        "scripts/summarize_pretrain.py",
        'get_secret("HF_TOKEN")',
    ):
        assert needle in code, needle
    assert "--resume {RESUME}" in code and 'RESUME = "auto"' in code
    assert "Continuity checklist and kill criteria" in marks
    for needle in ("±0.05", "0.5 nats", "Loss scale below 1", "epoch boundary", "lr_peak × 0.7"):
        assert needle in marks, needle
    assert "import torch\n" not in code and "from edgelm" not in code  # kernel stays torch-free
    nb = json.loads((REPO / "notebooks/kaggle/03_pretrain.ipynb").read_text(encoding="utf-8"))
    assert all(not c.get("outputs") for c in nb["cells"])


def test_phase7_code_never_reads_the_test_split():
    for rel in (
        "scripts/compute_token_budget.py",
        "scripts/summarize_pretrain.py",
        "scripts/pretrain_guard.py",
        "scripts/eval_val_loss.py",
        "notebooks/kaggle/03_pretrain.ipynb",
    ):
        text = (REPO / rel).read_text(encoding="utf-8")
        assert "test.bin" not in text and "test_file" not in text, rel


def test_no_secrets_in_phase7_files():
    pat = re.compile(r"hf_[A-Za-z0-9]{20,}|WANDB_API_KEY\s*=\s*['\"][0-9a-f]{20,}")
    for rel in ("notebooks/kaggle/03_pretrain.ipynb", "docs/training_log.md"):
        assert not pat.search((REPO / rel).read_text(encoding="utf-8")), rel
