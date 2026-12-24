"""Prepare TinyStories token shards (roadmap Phase 2).

Usage:
  python scripts/prepare_data.py --config configs/data_tinystories.yaml \
      --raw-dir data/raw --out-dir data/out [--sample-frac 0.01] [--workers 4] \
      [--no-download] [--data-card docs/data_card.md]

Use --sample-frac 0.01 for local development. The full run belongs in the Kaggle CPU notebook.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from edgelm.data.pipeline import prepare_data
from edgelm.data.stats import render_data_card
from edgelm.utils.config import load_data_prep_config


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--raw-dir", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--sample-frac", type=float, default=None, help="dev subsample, e.g. 0.01")
    p.add_argument("--workers", type=int, default=4, help="contamination-scan processes")
    p.add_argument("--no-download", action="store_true", help="use files already in --raw-dir")
    p.add_argument("--data-card", type=Path, default=None, help="also write the data card here")
    args = p.parse_args(argv)

    cfg = load_data_prep_config(args.config)
    t0 = time.perf_counter()

    def log(msg: str) -> None:
        print(f"[{time.perf_counter() - t0:8.1f}s] {msg}", flush=True)

    meta = prepare_data(
        cfg,
        args.raw_dir,
        args.out_dir,
        sample_frac=args.sample_frac,
        workers=args.workers,
        download=not args.no_download,
        log=log,
    )
    if args.data_card is not None:
        args.data_card.write_text(render_data_card(meta), encoding="utf-8")
        log(f"data card written to {args.data_card}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
