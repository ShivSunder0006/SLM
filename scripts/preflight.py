"""Before a Kaggle session: where will this session resume, and where will it stop?

    python scripts/preflight.py --config configs/edgelm_100m.yaml \\
        --ckpt-dir /kaggle/working/ckpt --data-dir /kaggle/input/... [--tok-per-s 50000]

Prints the resume step and tokens seen (newest complete local checkpoint), total and remaining
steps, and the projected stop step for this session: ``resume + tok/s * max_session_hours *
3600 / tokens_per_step``, capped at ``total_steps``. Without ``--tok-per-s`` the last
``tok_per_s`` in ``<ckpt-dir>/metrics.jsonl`` is used; with neither, no projection is made.
Needs no torch and no GPU. Exit 1 if the data shards are missing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from edgelm.utils.config import config_hash, load_config

METRICS_FILE = "metrics.jsonl"


def _latest_complete(root: Path) -> Path | None:
    if not root.is_dir():
        return None
    found = []
    for p in root.iterdir():
        if p.is_dir() and p.name.startswith("step_") and p.name[5:].isdigit():
            if (p / "COMPLETE").is_file():
                found.append((int(p.name[5:]), p))
    return max(found)[1] if found else None


def last_tok_per_s(metrics: Path) -> float | None:
    if not metrics.is_file():
        return None
    value = None
    for line in metrics.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(rec.get("tok_per_s"), (int, float)):
            value = float(rec["tok_per_s"])
    return value


def preflight(cfg, ckpt_dir: Path, data_dir: Path, world_size: int, tok_per_s: float | None):
    t = cfg.train
    tokens_per_step = t.micro_batch_size * t.grad_accum_steps * world_size * cfg.data.seq_len
    total_steps = t.total_tokens // tokens_per_step
    latest = _latest_complete(ckpt_dir)
    meta = json.loads((latest / "meta.json").read_text(encoding="utf-8")) if latest else {}
    step = int(meta.get("step", 0))
    if tok_per_s is None:
        tok_per_s = last_tok_per_s(ckpt_dir / METRICS_FILE)
    projected = None
    if tok_per_s:
        session_steps = int(tok_per_s * t.max_session_hours * 3600 // tokens_per_step)
        projected = min(total_steps, step + session_steps)
    missing = [
        name
        for name in (cfg.data.train_file, cfg.data.val_file, cfg.data.meta_file)
        if not (data_dir / name).is_file()
    ]
    return {
        "config_hash": config_hash(cfg),
        "checkpoint_config_hash": meta.get("config_hash"),
        "config_hash_matches": (meta.get("config_hash") == config_hash(cfg)) if meta else None,
        "resume_from": str(latest) if latest else None,
        "resume_step": step,
        "tokens_seen": int(meta.get("tokens_seen", 0)),
        "tokens_per_step": tokens_per_step,
        "total_steps": total_steps,
        "remaining_steps": max(0, total_steps - step),
        "max_session_hours": t.max_session_hours,
        "tok_per_s": tok_per_s,
        "projected_stop_step": projected,
        "missing_data_files": missing,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--override", action="append", default=[])
    p.add_argument("--ckpt-dir", type=Path, help="default: train.ckpt_dir")
    p.add_argument("--data-dir", type=Path, help="default: data.data_dir")
    p.add_argument("--world-size", type=int, default=2, help="GPUs the session will use")
    p.add_argument("--tok-per-s", type=float, help="global tokens/s (default: last measured)")
    p.add_argument("--max-session-hours", type=float)
    args = p.parse_args(argv)

    overrides = list(args.override)
    if args.max_session_hours is not None:
        overrides.append(f"train.max_session_hours={args.max_session_hours}")
    cfg = load_config(args.config, overrides)
    ckpt_dir = args.ckpt_dir or Path(cfg.train.ckpt_dir)
    data_dir = args.data_dir or Path(cfg.data.data_dir)
    report = preflight(cfg, ckpt_dir, data_dir, args.world_size, args.tok_per_s)
    print(json.dumps(report, indent=2))
    return 1 if report["missing_data_files"] else 0


if __name__ == "__main__":
    sys.exit(main())
