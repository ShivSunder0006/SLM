"""Turn the Phase 7 logs into ``benchmarks/results/pretrain_summary.json`` (no torch).

    python scripts/summarize_pretrain.py --metrics <ckpt_dir>/metrics.jsonl \\
        --config configs/edgelm_100m.yaml --data-meta benchmarks/results/phase2_full_meta.json \\
        --training-log docs/training_log.md [--full-val val_full.json] \\
        [--samples pretrain_samples.json] [--verify verify_final.json] \\
        --out benchmarks/results/pretrain_summary.json

``metrics.jsonl`` is the source of truth. The resumed sessions keep the earlier sessions'
records, because each checkpoint carries a copy and the trainer restores it. GPU-hours and
incidents come from the session table in ``docs/training_log.md``, which is filled in from the
Kaggle quota meter.

Conventions (as in ``benchmarks/pilot_checks.py``): a training record at ``step = k`` holds the
loss of optimizer step ``k - 1`` (computed before its update) and the LR used for it, so
``lr == lr_at(k - 1)``. Phase 7 logs every step (``log.log_every: 1``).

The check functions are also used live by ``scripts/pretrain_guard.py``. Rules (ADR-020):
- Spike: train loss more than 0.5 nats above the EMA of the earlier losses (decay 0.98, seeded
  with the first loss after warmup, as in ADR-018). It is unrecovered if the mean loss over the
  last 10 steps of the next 100 is still more than 0.5 above that pre-spike EMA.
- Resume continuity (P7-AC2, as P5-AC3): the resume step is the checkpoint step; the first
  record after it is the next logged step; its LR equals ``lr_at``; the W&B run id is unchanged;
  the restored ``{epoch, cursor}`` equals the one the data order implies for that step; and its
  loss is within 0.05 of the EMA (alpha 0.1) of the losses up to the resume step.
- Skipped steps (P7-AC3): fewer than 0.5% of the steps after warmup.
- Epoch boundaries (P7-AC4): the val loss at the last eval before epoch boundary k is the
  end-of-epoch-k value; the val loss "rose across the boundary" if the first eval after it is
  higher.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path
from typing import Any

from edgelm.training.lr_schedule import lr_at
from edgelm.utils.config import load_config

SPIKE_EMA_DECAY = 0.98
SPIKE_NATS = 0.5
SPIKE_RECOVERY_STEPS = 100
SPIKE_RECOVERY_WINDOW = 10
RESUME_EMA_ALPHA = 0.1
RESUME_LOSS_TOL = 0.05
STEP0_TOL = 0.3
THROUGHPUT_TOL = 0.10
THROUGHPUT_SKIP_STEPS = 20  # first steps of a session: compile and warm-up
THROUGHPUT_STEPS = 40
SKIP_FRAC_MAX = 0.005
MIN_LOSS_SCALE = 1.0
NONFINITE_PERSIST = 3  # consecutive non-finite losses = "persistent NaN"

GPU_HOURS_RE = re.compile(r"^(\d+):(\d{2})$")


# --------------------------------------------------------------------------- reading


def read_jsonl(path: Path | None) -> list[dict]:
    """All JSON records of a file, in order; tolerates a torn last line. [] if missing."""
    if path is None or not Path(path).is_file():
        return []
    out = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(rec, dict) and isinstance(rec.get("step"), int):
            out.append(rec)
    return out


def finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def is_train(r: dict) -> bool:
    return "loss" in r and "event" not in r


def is_val(r: dict) -> bool:
    return "val_loss" in r and "event" not in r


def by_step(records: list[dict]) -> list[dict]:
    """Last record per step, in step order."""
    d: dict[int, dict] = {}
    for r in records:
        d[int(r["step"])] = r
    return [d[s] for s in sorted(d)]


def train_records(records: list[dict]) -> list[dict]:
    return by_step([r for r in records if is_train(r)])


def val_records(records: list[dict]) -> list[dict]:
    return by_step([r for r in records if is_val(r)])


def start_events(records: list[dict]) -> list[tuple[int, dict]]:
    """``(index in records, event)`` for every ``start`` event, in file order."""
    return [(i, r) for i, r in enumerate(records) if r.get("event") == "start"]


def session_segments(records: list[dict]) -> list[dict[str, Any]]:
    """One entry per trainer start: its start event and the records up to the next start."""
    starts = start_events(records)
    out = []
    for n, (i, ev) in enumerate(starts):
        end = starts[n + 1][0] if n + 1 < len(starts) else len(records)
        out.append({"start": ev, "records": records[i + 1 : end]})
    return out


# --------------------------------------------------------------------------- data order


def expected_data_state(
    step: int,
    train_tokens: int,
    seq_len: int,
    micro_batch_size: int,
    world_size: int,
    grad_accum: int,
) -> dict[str, int]:
    """``{epoch, cursor}`` of ``PackedDataStream`` after ``step`` optimizer steps.

    Mirrors ``edgelm.data.loader``: an epoch is ``chunks_per_epoch // block`` micro-steps, the
    cursor advances by one block per micro-step and wraps lazily (at the start of the next
    micro-step), so after a whole epoch the state is ``{epoch, cursor = chunks_per_epoch}``.
    """
    n_chunks = (train_tokens - 1) // seq_len
    block = world_size * micro_batch_size
    blocks_per_epoch = n_chunks // block
    if blocks_per_epoch <= 0:
        raise ValueError("fewer chunks than one block")
    k = step * grad_accum
    if k == 0:
        return {"epoch": 0, "cursor": 0}
    return {
        "epoch": (k - 1) // blocks_per_epoch,
        "cursor": ((k - 1) % blocks_per_epoch + 1) * block,
    }


# --------------------------------------------------------------------------- checks


def ema(values: list[float], alpha: float) -> float | None:
    e = None
    for v in values:
        e = v if e is None else alpha * v + (1 - alpha) * e
    return e


def spikes(train: list[dict], warmup_steps: int, final: bool = False) -> list[dict[str, Any]]:
    """Spikes after warmup and whether each recovered (None while undecided).

    A spike opens when ``loss - ema_prev > SPIKE_NATS``; while it is being judged (the next
    ``SPIKE_RECOVERY_STEPS`` steps), later exceedances belong to it. It is decided once a record
    at or after ``step + SPIKE_RECOVERY_STEPS`` exists, or, with ``final``, at the end of the log.
    """
    window = [r for r in train if r["step"] > warmup_steps and finite(r["loss"])]
    out: list[dict[str, Any]] = []
    e = None
    for r in window:
        loss, step = r["loss"], r["step"]
        open_spike = out and out[-1]["step"] + SPIKE_RECOVERY_STEPS >= step
        if e is not None and loss - e > SPIKE_NATS and not open_spike:
            out.append({"step": step, "loss": loss, "ema_before": e, "excess": loss - e})
        e = loss if e is None else SPIKE_EMA_DECAY * e + (1 - SPIKE_EMA_DECAY) * loss
    last_step = window[-1]["step"] if window else 0
    for s in out:
        end = s["step"] + SPIKE_RECOVERY_STEPS
        tail = [r["loss"] for r in window if end - SPIKE_RECOVERY_WINDOW < r["step"] <= end]
        if last_step < end and not final:
            s["recovered"] = None
        elif not tail:
            s["recovered"] = None
        else:
            s["tail_mean"] = statistics.fmean(tail)
            s["recovered"] = s["tail_mean"] - s["ema_before"] <= SPIKE_NATS
    return out


def max_consecutive_nonfinite(train: list[dict]) -> int:
    worst = run = 0
    for r in train:
        run = 0 if finite(r["loss"]) else run + 1
        worst = max(worst, run)
    return worst


def skipped_after_warmup(train: list[dict], warmup_steps: int) -> dict[str, Any]:
    base = [r for r in train if r["step"] <= warmup_steps]
    tail = [r for r in train if r["step"] > warmup_steps]
    if not tail:
        return {"steps": 0, "skipped": None, "fraction": None}
    s0 = base[-1]["skipped_steps"] if base else 0
    step0 = base[-1]["step"] if base else 0
    steps = tail[-1]["step"] - step0
    skipped = tail[-1]["skipped_steps"] - s0
    return {"steps": steps, "skipped": skipped, "fraction": skipped / steps if steps else None}


def session_throughput(segment_train: list[dict], start_step: int) -> float | None:
    """Median tok/s of a session's records ``start + 21 .. start + 60`` (after compile)."""
    lo, hi = (
        start_step + THROUGHPUT_SKIP_STEPS,
        start_step + THROUGHPUT_SKIP_STEPS + THROUGHPUT_STEPS,
    )
    vals = [
        r["tok_per_s"] for r in segment_train if lo < r["step"] <= hi and finite(r.get("tok_per_s"))
    ]
    return statistics.median(vals) if len(vals) >= THROUGHPUT_STEPS // 2 else None


def first_logged_step(resume_step: int, log_every: int, total_steps: int) -> int:
    return min(total_steps, (resume_step // log_every + 1) * log_every)


def resume_check(
    records: list[dict],
    seg_index: int,
    train_cfg: dict[str, Any],
    log_every: int,
    data: dict[str, int],
) -> dict[str, Any]:
    """Continuity checks for the resumed session ``seg_index`` (see the module docstring).

    ``data``: ``train_tokens, seq_len, micro_batch_size, world_size, grad_accum``.
    ``status`` is ``pending`` until the first record after the resume exists.
    """
    segs = session_segments(records)
    seg = segs[seg_index]
    ev = seg["start"]
    first_ev = segs[0]["start"]
    resume_step = int(ev["step"])
    start_idx = start_events(records)[seg_index][0]
    pre = [r for r in train_records(records[:start_idx]) if r["step"] <= resume_step]
    post = train_records(seg["records"])
    expected_first = first_logged_step(resume_step, log_every, int(ev["total_steps"]))
    first = post[0] if post else None
    pre_ema = ema([r["loss"] for r in pre if finite(r["loss"])], RESUME_EMA_ALPHA)
    expected_state = expected_data_state(resume_step, **data)
    out: dict[str, Any] = {
        "session": seg_index,
        "resumed_from": ev.get("resumed_from"),
        "resume_step": resume_step,
        "pre_stop_ema": pre_ema,
        "data_state_restored": ev.get("data_state"),
        "data_state_expected": expected_state,
        "wandb_run_id": ev.get("wandb_run_id"),
        "config_hash_unchanged": ev.get("config_hash") == first_ev.get("config_hash"),
        "config_changes": ev.get("config_changes") or [],
    }
    if first is None:
        return {**out, "status": "pending", "checks": {}}
    lr_expected = lr_at(
        first["step"] - 1,
        train_cfg["warmup_steps"],
        int(ev["total_steps"]),
        train_cfg["lr_peak"],
        train_cfg["lr_min"],
    )
    delta = abs(first["loss"] - pre_ema) if pre_ema is not None and finite(first["loss"]) else None
    checks = {
        "resumed_from_checkpoint_step": ev.get("resumed_from") == f"step_{resume_step}",
        "first_step_continues": first["step"] == expected_first,
        "lr_matches_schedule": finite(first.get("lr"))
        and math.isclose(first["lr"], lr_expected, rel_tol=1e-9),
        "wandb_run_id_unchanged": bool(ev.get("wandb_run_id"))
        and ev.get("wandb_run_id") == first_ev.get("wandb_run_id"),
        "data_state_matches": ev.get("data_state") == expected_state,
        "loss_within_tol": delta is not None and delta <= RESUME_LOSS_TOL,
    }
    return {
        **out,
        "status": "pass" if all(checks.values()) else "fail",
        "checks": checks,
        "first_step": first["step"],
        "first_step_expected": expected_first,
        "first_loss": first["loss"],
        "loss_delta": delta,
        "lr_logged": first.get("lr"),
        "lr_expected": lr_expected,
    }


def step0_check(records: list[dict], seg_index: int, vocab_size: int) -> dict[str, Any]:
    """Fresh start: the step-0 loss (record ``step = 1``) is within 0.3 of ln(vocab)."""
    post = train_records(session_segments(records)[seg_index]["records"])
    first = next((r for r in post if r["step"] == 1), None)
    target = math.log(vocab_size)
    if first is None:
        return {"status": "pending", "target": target}
    ok = finite(first["loss"]) and abs(first["loss"] - target) <= STEP0_TOL
    return {"status": "pass" if ok else "fail", "target": target, "step0_loss": first["loss"]}


def epoch_boundaries(train: list[dict], val: list[dict]) -> list[dict[str, Any]]:
    """Val loss just before and just after each epoch boundary crossed so far."""
    epoch_at = {r["step"]: r.get("epoch") for r in train if finite(r.get("epoch"))}
    steps = sorted(epoch_at)

    def epoch_of(step: int) -> float | None:
        if step in epoch_at:
            return epoch_at[step]
        prior = [s for s in steps if s <= step]
        return epoch_at[prior[-1]] if prior else None

    vals = [(v["step"], epoch_of(v["step"]), v["val_loss"]) for v in val if finite(v["val_loss"])]
    vals = [(s, e, x) for s, e, x in vals if e is not None]
    out = []
    last_epoch = max((e for _, e, _ in vals), default=0.0)
    for k in range(1, int(math.floor(last_epoch)) + 1):
        # epoch_float == k exactly means epoch k has just been completed (the loader wraps
        # lazily), so that eval is the end-of-epoch-k value
        before = [(s, x) for s, e, x in vals if e <= k]
        after = [(s, x) for s, e, x in vals if e > k]
        if not before:
            continue
        b = before[-1]
        a = after[0] if after else None
        out.append(
            {
                "boundary": k,
                "val_step_before": b[0],
                "val_before": b[1],
                "val_step_after": a[0] if a else None,
                "val_after": a[1] if a else None,
                "rose": (a[1] > b[1]) if a else None,
            }
        )
    return out


# --------------------------------------------------------------------------- training log


def parse_gpu_hours(cell: str) -> float | None:
    cell = cell.strip()
    m = GPU_HOURS_RE.match(cell)
    if m:
        return int(m.group(1)) + int(m.group(2)) / 60
    try:
        return float(cell)
    except ValueError:
        return None


def parse_training_log(text: str) -> list[dict[str, Any]]:
    """Rows of the markdown table whose header starts with ``| Session |``."""
    rows: list[dict[str, Any]] = []
    header: list[str] | None = None
    for line in text.splitlines():
        s = line.strip()
        if not s.startswith("|"):
            if header is not None:
                break  # the table ended
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if header is None:
            if cells and cells[0].lower() == "session":
                header = [c.lower() for c in cells]
            continue
        if set("".join(cells)) <= set("-: "):
            continue
        row = dict(zip(header, cells, strict=False))  # short rows: missing cells
        rows.append(
            {
                "session": row.get("session", ""),
                "gpu_hours": parse_gpu_hours(row.get("gpu-h", "")),
                "incidents": row.get("incidents", ""),
                "raw": row,
            }
        )
    return rows


def incidents_from_log(rows: list[dict[str, Any]]) -> list[str]:
    out = []
    for r in rows:
        text = r["incidents"].strip()
        if text and text.lower() not in ("none", "-", "—") and "[TO MEASURE]" not in text:
            out.append(f"{r['session']}: {text}")
    return out


# --------------------------------------------------------------------------- summary


def summarize(
    records: list[dict],
    cfg: Any,
    train_tokens: int,
    log_rows: list[dict[str, Any]] | None = None,
    full_val: dict | None = None,
    samples: Any = None,
    verify: dict | None = None,
) -> dict[str, Any]:
    t = cfg.train
    train = train_records(records)
    val = val_records(records)
    segs = session_segments(records)
    if not train or not segs:
        raise ValueError("metrics hold no training records or no start event")
    first_ev = segs[0]["start"]
    total_steps = int(first_ev["total_steps"])
    tokens_per_step = int(first_ev["tokens_per_step"])
    world = int(first_ev["world_size"])
    data = {
        "train_tokens": train_tokens,
        "seq_len": cfg.data.seq_len,
        "micro_batch_size": t.micro_batch_size,
        "world_size": world,
        "grad_accum": t.grad_accum_steps,
    }
    train_cfg = {"warmup_steps": t.warmup_steps, "lr_peak": t.lr_peak, "lr_min": t.lr_min}

    sessions, train_time, trained_tokens = [], 0.0, 0
    for n, seg in enumerate(segs):
        ev = seg["start"]
        recs = train_records(seg["records"])
        prev, seg_time = int(ev["step"]), 0.0
        for r in recs:
            if finite(r.get("step_time_s")):
                seg_time += r["step_time_s"] * (r["step"] - prev)
            prev = r["step"]
        steps = (recs[-1]["step"] - int(ev["step"])) if recs else 0
        stop = next((r for r in reversed(seg["records"]) if r.get("event") == "stop"), None)
        times = [r["time"] for r in seg["records"] if finite(r.get("time"))]
        sessions.append(
            {
                "index": n,
                "resumed_from": ev.get("resumed_from"),
                "start_step": int(ev["step"]),
                "end_step": recs[-1]["step"] if recs else int(ev["step"]),
                "steps": steps,
                "tokens": steps * tokens_per_step,
                "wall_hours": (max(times) - ev["time"]) / 3600
                if times and finite(ev.get("time"))
                else None,
                "train_hours": seg_time / 3600,
                "mean_tok_s": steps * tokens_per_step / seg_time if seg_time > 0 else None,
                "median_tok_s_after_compile": session_throughput(recs, int(ev["step"])),
                "stop_reason": stop.get("reason") if stop else None,
            }
        )
        train_time += seg_time
        trained_tokens += steps * tokens_per_step

    resumes = [
        resume_check(records, n, train_cfg, cfg.log.log_every, data)
        for n, seg in enumerate(segs)
        if seg["start"].get("resumed_from")
    ]
    sp = spikes(train, t.warmup_steps, final=True)
    skip = skipped_after_warmup(train, t.warmup_steps)
    bounds = epoch_boundaries(train, val)
    best = min((v for v in val if finite(v["val_loss"])), key=lambda v: v["val_loss"], default=None)
    last = train[-1]
    final_val = val[-1]["val_loss"] if val else None
    end_epoch1 = next((b["val_before"] for b in bounds if b["boundary"] == 1), None)
    gpu = [r["gpu_hours"] for r in (log_rows or [])]
    gpu_hours = sum(gpu) if gpu and all(g is not None for g in gpu) else None
    scales = [r["loss_scale"] for r in train if finite(r.get("loss_scale"))]
    stop = next((r for r in reversed(records) if r.get("event") == "stop"), None)
    early_stop = any(b["rose"] for b in bounds)

    summary: dict[str, Any] = {
        "format_version": 1,
        "config_hash": first_ev.get("config_hash"),
        "wandb_run_id": first_ev.get("wandb_run_id"),
        "n_params": first_ev.get("n_params"),
        "tokens": int(last["tokens_seen"]),
        "steps": int(last["step"]),
        "total_steps": total_steps,
        "tokens_per_step": tokens_per_step,
        "epochs": int(last["tokens_seen"]) / train_tokens,
        "loader_epoch_at_end": last.get("epoch"),
        "gpu_hours": gpu_hours,
        "gpu_hours_by_session": [
            {"session": r["session"], "gpu_hours": r["gpu_hours"]} for r in log_rows or []
        ],
        "mean_tok_s": trained_tokens / train_time if train_time > 0 else None,
        "final_val_loss": final_val,
        "final_val_step": val[-1]["step"] if val else None,
        "best_val_loss": best["val_loss"] if best else None,
        "best_step": best["step"] if best else None,
        "val_end_of_epoch": {str(b["boundary"]): b["val_before"] for b in bounds},
        "epoch_boundaries": bounds,
        "early_stop_rule_triggered": early_stop,
        "full_val": full_val,
        "skipped_steps": int(last["skipped_steps"]),
        "skipped_after_warmup": skip,
        "spikes": sp,
        "min_loss_scale": min(scales) if scales else None,
        "max_consecutive_nonfinite_loss": max_consecutive_nonfinite(train),
        "n_resumes": len(resumes),
        "resume_checks": resumes,
        "sessions": sessions,
        "stop_reason": stop.get("reason") if stop else None,
        "incidents": incidents_from_log(log_rows or []),
        "n_samples": len(samples["samples"]) if isinstance(samples, dict) else None,
        "samples_step": samples.get("step") if isinstance(samples, dict) else None,
        "verify_final": {k: verify.get(k) for k in ("ok", "step", "errors", "path")}
        if verify
        else None,
    }
    summary["acceptance"] = acceptance(summary, total_steps, end_epoch1)
    return summary


def _status(ok: bool | None) -> str:
    return "pending" if ok is None else ("pass" if ok else "fail")


def acceptance(s: dict[str, Any], total_steps: int, end_epoch1: float | None) -> dict[str, Any]:
    reached = s["steps"] >= total_steps or s["early_stop_rule_triggered"]
    verify = s["verify_final"]
    ac1 = (
        None
        if verify is None
        else bool(reached and verify.get("ok") and verify.get("step") == s["steps"])
    )
    resumes = s["resume_checks"]
    ac2 = all(r["status"] == "pass" for r in resumes) if resumes else None
    frac = s["skipped_after_warmup"]["fraction"]
    unrecovered = [x for x in s["spikes"] if x.get("recovered") is False]
    ac3 = None if frac is None else (not unrecovered and frac < SKIP_FRAC_MAX)
    final = s["final_val_loss"]
    ac4 = s["early_stop_rule_triggered"] or (
        None if final is None or end_epoch1 is None else final < end_epoch1
    )
    ac5 = None if s["gpu_hours"] is None else s["gpu_hours"] <= 18.0
    measured = [
        s["gpu_hours"],
        s["mean_tok_s"],
        s["final_val_loss"],
        s["best_val_loss"],
        s["full_val"],
    ]
    ac6 = all(v is not None for v in measured)
    return {
        "P7-AC1": {"status": _status(ac1), "steps": s["steps"], "total_steps": total_steps},
        "P7-AC2": {"status": _status(ac2), "n_resumes": len(resumes)},
        "P7-AC3": {
            "status": _status(ac3),
            "unrecovered_spikes": len(unrecovered),
            "skipped_fraction_after_warmup": frac,
        },
        "P7-AC4": {
            "status": _status(ac4),
            "final_val_loss": final,
            "val_end_of_epoch_1": end_epoch1,
            "early_stop_rule_triggered": s["early_stop_rule_triggered"],
        },
        "P7-AC5": {
            "status": _status(ac5),
            "gpu_hours": s["gpu_hours"],
            "budget": 18.0,
            "note": "18 h plus any documented contingency; training_log.md must be complete",
        },
        "P7-AC6": {"status": _status(ac6)},
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--metrics", required=True, type=Path)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--data-meta", required=True, type=Path)
    p.add_argument("--training-log", type=Path)
    p.add_argument("--full-val", type=Path, help="JSON from scripts/eval_val_loss.py")
    p.add_argument("--samples", type=Path, help="JSON from scripts/generate_samples.py")
    p.add_argument("--verify", type=Path, help="JSON report from scripts/verify_checkpoint.py")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args(argv)

    def load(path: Path | None) -> Any:
        return json.loads(path.read_text(encoding="utf-8")) if path and path.is_file() else None

    cfg = load_config(args.config)
    meta = load(args.data_meta)
    train_tokens = int(meta["splits"]["train"]["n_tokens"])
    rows = (
        parse_training_log(args.training_log.read_text(encoding="utf-8"))
        if args.training_log
        else []
    )
    summary = summarize(
        read_jsonl(args.metrics),
        cfg,
        train_tokens,
        rows,
        load(args.full_val),
        load(args.samples),
        load(args.verify),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for k, v in summary["acceptance"].items():
        print(f"[summary] {k}: {v['status']}")
    print(f"[summary] wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
