"""Turn the Phase 5 logs into pass/fail evidence for P5-AC1..AC5 (pure Python, no torch).

    python benchmarks/pilot_checks.py \\
        --config configs/pilot_10m.yaml --data-meta <data_dir>/meta.json \\
        --overfit /kaggle/working/ckpt_overfit/metrics.jsonl \\
        --pilot /kaggle/working/ckpt_pilot/metrics.jsonl \\
        --prekill /kaggle/working/ckpt_pilot/metrics_prekill.jsonl \\
        --kill-report /kaggle/working/ckpt_pilot/kill_report.json \\
        --smoke /kaggle/working/ckpt_smoke/metrics.jsonl \\
        --sweep benchmarks/results/throughput_t4x2.json \\
        --out /kaggle/working/results/pilot_summary.json

Every section is optional; a missing input yields ``"status": "not run"`` for that criterion.
The human checks (P5-AC2 sample quality, P5-AC6 GPU-hours from the Kaggle meter) are listed
as ``"manual"``.

Conventions: a training record logged at ``step = k`` holds the loss of optimizer step ``k-1``
(computed before its update) and the LR used for it, so the step-0 loss is the ``step = 1``
record and the LR at record ``k`` must equal ``lr_at(k - 1)``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from edgelm.training.lr_schedule import lr_at  # noqa: E402  (pure Python, no torch)

OVERFIT_TARGET = 0.1
OVERFIT_STEPS = 300
SKIP_RATE_MAX = 0.01
SKIP_AFTER = 50
STEP0_TOL = 0.3
SPIKE_MAX = 0.5
RESUME_LOSS_TOL = 0.05
EMA_ALPHA = 0.1
SWEEP_MICRO_BS = (8, 16, 32, 64)
SWEEP_WORLDS = (1, 2)
SWEEP_COMPILE = ("off", "on")
MAX_RESERVED_GB = 13.5


# --------------------------------------------------------------------------- helpers


def read_jsonl(path: Path | None) -> list[dict] | None:
    if path is None or not Path(path).is_file():
        return None
    out = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def train_records(records: list[dict]) -> list[dict]:
    """Training records (with ``loss``), last occurrence per step, in step order."""
    by_step: dict[int, dict] = {}
    for r in records:
        if "loss" in r and isinstance(r.get("loss"), (int, float)):
            by_step[int(r["step"])] = r
    return [by_step[s] for s in sorted(by_step)]


def ema_series(values: list[float], alpha: float = EMA_ALPHA) -> list[float]:
    out: list[float] = []
    for v in values:
        out.append(v if not out else alpha * v + (1 - alpha) * out[-1])
    return out


def max_spike(values: list[float], alpha: float = EMA_ALPHA) -> tuple[float, int | None]:
    """Largest ``value[t] - ema[t-1]`` and its index."""
    ema = ema_series(values, alpha)
    worst, at = -math.inf, None
    for t in range(1, len(values)):
        d = values[t] - ema[t - 1]
        if d > worst:
            worst, at = d, t
    return (worst if at is not None else 0.0), at


def skip_rate(recs: list[dict], after_step: int = SKIP_AFTER) -> float | None:
    """Fraction of optimizer steps skipped after ``after_step`` (from the cumulative counter)."""
    base = [r for r in recs if r["step"] <= after_step]
    tail = [r for r in recs if r["step"] > after_step]
    if not tail:
        return None
    start_skips = base[-1]["skipped_steps"] if base else 0
    start_step = base[-1]["step"] if base else 0
    steps = tail[-1]["step"] - start_step
    return (tail[-1]["skipped_steps"] - start_skips) / steps if steps > 0 else None


def _status(ok: bool | None) -> str:
    return "not run" if ok is None else ("pass" if ok else "fail")


# --------------------------------------------------------------------------- checks


def check_overfit(records: list[dict] | None) -> dict[str, Any]:
    if not records:
        return {"status": "not run"}
    recs = train_records(records)
    losses = [r["loss"] for r in recs if r["step"] <= OVERFIT_STEPS]
    first = next((r["step"] for r in recs if r["loss"] < OVERFIT_TARGET), None)
    rate = skip_rate(recs)
    start = next((r for r in records if r.get("event") == "start"), {})
    ok = (
        first is not None
        and first <= OVERFIT_STEPS
        and (rate is None or rate <= SKIP_RATE_MAX)
        and start.get("amp") == "fp16"
    )
    return {
        "status": _status(ok),
        "amp": start.get("amp"),
        "first_step_below_target": first,
        "target": OVERFIT_TARGET,
        "min_loss": min(losses) if losses else None,
        "skip_rate_after_50": rate,
        "final_loss_scale": recs[-1].get("loss_scale") if recs else None,
    }


def check_pilot(records: list[dict] | None, vocab_size: int, unigram_entropy: float | None):
    if not records:
        return {"status": "not run"}
    recs = train_records(records)
    losses = [r["loss"] for r in recs]
    step0 = next((r["loss"] for r in recs if r["step"] == 1), None)
    expected0 = math.log(vocab_size)
    vals = [r for r in records if isinstance(r.get("val_loss"), (int, float))]
    final_val = vals[-1]["val_loss"] if vals else None
    spike, at = max_spike(losses)
    ok0 = step0 is not None and abs(step0 - expected0) <= STEP0_TOL
    ok_val = final_val is not None and unigram_entropy is not None and final_val < unigram_entropy
    ok_spike = spike <= SPIKE_MAX
    return {
        "status": _status(ok0 and ok_val and ok_spike),
        "step0_loss": step0,
        "expected_step0_loss": expected0,
        "step0_ok": ok0,
        "final_val_loss": final_val,
        "train_unigram_entropy_nats": unigram_entropy,
        "final_val_below_entropy": ok_val,
        "max_spike_over_ema": spike,
        "max_spike_step": recs[at]["step"] if at is not None else None,
        "spike_ok": ok_spike,
        "final_step": recs[-1]["step"] if recs else None,
        "final_train_loss": losses[-1] if losses else None,
        "skip_rate_after_50": skip_rate(recs),
        "samples_read_as_english": "manual",
    }


def check_resume(
    final: list[dict] | None,
    prekill: list[dict] | None,
    kill_report: dict | None,
    train_cfg: dict | None,
) -> dict[str, Any]:
    if not final or not prekill or not kill_report or not kill_report.get("killed"):
        return {"status": "not run"}
    ckpt_step = kill_report.get("latest_complete_step_after_kill")
    ckpt_meta = kill_report.get("checkpoint_meta", {})
    starts = [r for r in final if r.get("event") == "start"]
    resume_start = next((s for s in starts if s.get("resumed_from")), None)
    first_start = starts[0] if starts else {}

    pre = [r for r in train_records(prekill) if r["step"] <= (ckpt_step or 0)]
    pre_ema = ema_series([r["loss"] for r in pre])[-1] if pre else None
    post = {r["step"]: r for r in train_records(final)}
    first_post = post.get((ckpt_step or 0) + 1)
    loss_delta = abs(first_post["loss"] - pre_ema) if first_post and pre_ema is not None else None
    lr_expected = lr_ok = None
    if first_post and train_cfg and resume_start:
        lr_expected = lr_at(
            ckpt_step,
            train_cfg["warmup_steps"],
            resume_start["total_steps"],
            train_cfg["lr_peak"],
            train_cfg["lr_min"],
        )
        lr_ok = math.isclose(first_post["lr"], lr_expected, rel_tol=1e-9)

    # steps run both before the kill and again after the resume: GPU kernels are not bitwise
    # deterministic, so expect small but non-zero differences
    pre_all = {r["step"]: r for r in train_records(prekill)}
    overlap = sorted(s for s in pre_all if s > (ckpt_step or 0) and s in post)
    overlap_max = max((abs(pre_all[s]["loss"] - post[s]["loss"]) for s in overlap), default=None)

    checks = {
        "resumed_from_last_complete": bool(
            resume_start and resume_start.get("resumed_from") == f"step_{ckpt_step}"
        ),
        "first_loss_within_tol": loss_delta is not None and loss_delta <= RESUME_LOSS_TOL,
        "lr_matches_schedule": bool(lr_ok),
        "wandb_run_id_unchanged": bool(
            resume_start
            and resume_start.get("wandb_run_id")
            and resume_start.get("wandb_run_id") == first_start.get("wandb_run_id")
            and resume_start.get("wandb_run_id") == ckpt_meta.get("wandb_run_id")
        ),
        "data_cursor_matches": bool(
            resume_start
            and ckpt_meta.get("data_state")
            and resume_start.get("data_state") == ckpt_meta.get("data_state")
        ),
    }
    return {
        "status": _status(all(checks.values())),
        "checks": checks,
        "step_at_kill": kill_report.get("step_at_kill"),
        "resumed_from_step": ckpt_step,
        "pre_kill_ema": pre_ema,
        "first_post_resume_loss": first_post["loss"] if first_post else None,
        "first_post_resume_loss_delta": loss_delta,
        "lr_logged": first_post["lr"] if first_post else None,
        "lr_expected": lr_expected,
        "wandb_run_id": resume_start.get("wandb_run_id") if resume_start else None,
        "data_state_restored": resume_start.get("data_state") if resume_start else None,
        "data_state_checkpoint": ckpt_meta.get("data_state"),
        "replayed_steps": len(overlap),
        "replayed_max_abs_loss_diff": overlap_max,
    }


def check_smoke(records: list[dict] | None) -> dict[str, Any]:
    if not records:
        return {"status": "not run"}
    recs = train_records(records)
    losses = [r["loss"] for r in recs]
    finite = all(math.isfinite(v) for v in losses) and bool(losses)
    k = max(1, min(10, len(losses) // 4))
    decreasing = finite and sum(losses[-k:]) / k < sum(losses[:k]) / k
    ckpts = [r for r in records if r.get("event") == "checkpoint"]
    hub = next((r for r in reversed(records) if r.get("event") == "hub"), {})
    uploads = hub.get("upload_seconds", {})
    measured = bool(uploads)
    return {
        "status": _status(finite and decreasing and measured),
        "steps": recs[-1]["step"] if recs else 0,
        "finite": finite,
        "loss_first_mean": sum(losses[:k]) / k if losses else None,
        "loss_last_mean": sum(losses[-k:]) / k if losses else None,
        "decreasing": decreasing,
        "ckpt_save_s": [r.get("ckpt_save_s") for r in ckpts],
        "upload_seconds": uploads,
        "upload_errors": hub.get("n_errors"),
        "tok_per_s_last": recs[-1].get("tok_per_s") if recs else None,
        "max_mem_gb_last": recs[-1].get("max_mem_gb") if recs else None,
    }


def check_sweep(sweep: dict | None, config_name: str, chosen_key: str | None) -> dict[str, Any]:
    if not sweep:
        return {"status": "not run"}
    points = sweep.get("points", {})
    expected = [
        f"{config_name}|world={w}|micro_bs={m}|compile={c}"
        for w in SWEEP_WORLDS
        for c in SWEEP_COMPILE
        for m in SWEEP_MICRO_BS
    ]
    missing = [k for k in expected if k not in points]
    chosen = points.get(chosen_key) if chosen_key else None
    mem_ok = bool(chosen and chosen.get("max_mem_reserved_gb", math.inf) <= MAX_RESERVED_GB)
    return {
        "status": _status(not missing and mem_ok),
        "n_points": len(expected) - len(missing),
        "missing": missing,
        "statuses": {k: points[k].get("status") for k in expected if k in points},
        "chosen": chosen_key,
        "chosen_max_mem_reserved_gb": chosen.get("max_mem_reserved_gb") if chosen else None,
        "chosen_tok_per_s": chosen.get("tok_per_s") if chosen else None,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", type=Path, help="pilot config (for the LR check)")
    p.add_argument("--override", action="append", default=[], help="as passed to train.py")
    p.add_argument("--data-meta", type=Path, help="Phase 2 meta.json (unigram entropy)")
    p.add_argument("--vocab-size", type=int, default=8192)
    p.add_argument("--overfit", type=Path)
    p.add_argument("--pilot", type=Path)
    p.add_argument("--prekill", type=Path)
    p.add_argument("--kill-report", type=Path)
    p.add_argument("--smoke", type=Path)
    p.add_argument("--sweep", type=Path)
    p.add_argument("--sweep-config-name", default="edgelm_100m")
    p.add_argument("--chosen", help="sweep point key used for the 100M smoke test")
    p.add_argument("--out", type=Path)
    args = p.parse_args(argv)

    entropy = None
    if args.data_meta and args.data_meta.is_file():
        entropy = json.loads(args.data_meta.read_text(encoding="utf-8"))["stats"][
            "train_unigram_entropy_nats"
        ]
    train_cfg = None
    if args.config:
        from edgelm.utils.config import load_config  # pure Python

        t = load_config(args.config, args.override).train
        train_cfg = {"warmup_steps": t.warmup_steps, "lr_peak": t.lr_peak, "lr_min": t.lr_min}
    kill = (
        json.loads(args.kill_report.read_text(encoding="utf-8"))
        if args.kill_report and args.kill_report.is_file()
        else None
    )
    sweep = (
        json.loads(args.sweep.read_text(encoding="utf-8"))
        if args.sweep and args.sweep.is_file()
        else None
    )
    summary = {
        "P5-AC1_overfit_gpu": check_overfit(read_jsonl(args.overfit)),
        "P5-AC1_gpu_pytest": "see the pytest -m gpu cell output",
        "P5-AC2_pilot": check_pilot(read_jsonl(args.pilot), args.vocab_size, entropy),
        "P5-AC3_kill_resume": check_resume(
            read_jsonl(args.pilot), read_jsonl(args.prekill), kill, train_cfg
        ),
        "P5-AC4_sweep": check_sweep(sweep, args.sweep_config_name, args.chosen),
        "P5-AC5_100m_smoke": check_smoke(read_jsonl(args.smoke)),
        "P5-AC6_gpu_hours": "manual: read the Kaggle quota meter before and after the session",
    }
    text = json.dumps(summary, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
