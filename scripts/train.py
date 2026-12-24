"""EdgeLM training entry point. Launch with torchrun (never in-notebook multiprocessing):

    torchrun --standalone --nproc_per_node=2 scripts/train.py \\
        --config configs/pilot_10m.yaml --resume auto --max-session-hours 8.6

Single process (no torchrun) also works, e.g. for CPU smoke runs. Exit code 0 means the run
stopped gracefully (finished, session time limit, SIGTERM/SIGINT or --stop-after-steps) and
its last checkpoint and upload are complete.
"""

from __future__ import annotations

import argparse
import json
import sys

from edgelm.training.distributed import cleanup, setup_distributed
from edgelm.training.trainer import Trainer
from edgelm.utils.config import config_hash, load_config


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", required=True, help="experiment YAML (configs/*.yaml)")
    p.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="SECTION.KEY=VALUE",
        help="config override, repeatable (e.g. train.lr_peak=3e-4)",
    )
    p.add_argument(
        "--resume",
        default="auto",
        help="auto (local -> Hub -> fresh), none (fresh; refuses a non-empty ckpt dir) or a path",
    )
    p.add_argument("--max-session-hours", type=float, help="overrides train.max_session_hours")
    p.add_argument("--data-dir", help="overrides data.data_dir")
    p.add_argument("--ckpt-dir", help="overrides train.ckpt_dir")
    p.add_argument(
        "--allow-config-change",
        action="store_true",
        help="resume although the config hash, world size or data changed (logged)",
    )
    p.add_argument(
        "--overfit-one-batch", action="store_true", help="debug: train on the first batch only"
    )
    p.add_argument("--no-wandb", action="store_true", help="log to metrics.jsonl only")
    p.add_argument(
        "--stop-after-steps",
        type=int,
        help="stop gracefully after this many optimizer steps in this session (kill/resume tests)",
    )
    p.add_argument("--device", choices=["cuda", "cpu"], help="force a device (default: auto)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    overrides = list(args.override)
    if args.max_session_hours is not None:
        overrides.append(f"train.max_session_hours={args.max_session_hours}")
    if args.data_dir:
        overrides.append(f"data.data_dir={args.data_dir}")
    if args.ckpt_dir:
        overrides.append(f"train.ckpt_dir={args.ckpt_dir}")
    cfg = load_config(args.config, overrides)

    dist = setup_distributed(device=args.device)
    try:
        if dist.is_main:
            print(f"[edgelm] config={args.config} config_hash={config_hash(cfg)}", flush=True)
        trainer = Trainer(
            cfg,
            dist,
            resume=args.resume,
            allow_config_change=args.allow_config_change,
            overfit_one_batch=args.overfit_one_batch,
            use_wandb=not args.no_wandb,
            stop_after_steps=args.stop_after_steps,
        )
        if dist.is_main and trainer.config_changes:
            print(f"[edgelm] WARNING resuming with changes: {trainer.config_changes}", flush=True)
        summary = trainer.train()
        if dist.is_main:
            print("[edgelm] summary " + json.dumps(summary), flush=True)
    finally:
        cleanup()
    return 0


if __name__ == "__main__":
    sys.exit(main())
