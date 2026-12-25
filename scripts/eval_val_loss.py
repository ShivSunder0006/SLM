"""Val loss of a checkpoint on the whole val split (Phase 7 final cell).

    python scripts/eval_val_loss.py --ckpt /kaggle/working/ckpt --data-dir <data_dir> \\
        --out /kaggle/working/results/val_full.json [--batch 4] [--device cuda]

Same protocol as the trainer's periodic eval, but over every chunk instead of the first
``eval_batches`` batches: val.bin is cut into chunks of ``seq_len + 1`` tokens (packed across
documents, unpermuted), and the loss is the mean next-token cross-entropy over all of them. FP16
autocast on CUDA, FP32 on CPU. Chunks beyond a whole number of batches are left out, and the
report says how many. This is not the Phase 8 per-document perplexity protocol.

``--ckpt`` is a ``step_<N>`` dir or a checkpoint root (the newest complete one is used).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

from edgelm.data.loader import fixed_eval_batches
from edgelm.data.shards import open_shard
from edgelm.model.transformer import EdgeLMForCausalLM
from edgelm.model.weights_io import load_weights
from edgelm.training.checkpoint import (
    CONFIG_FILE,
    MODEL_FILE,
    find_latest_complete,
    is_complete,
    read_ckpt_meta,
)
from edgelm.utils.config import load_config


@torch.no_grad()
def full_val_loss(
    model: torch.nn.Module, tokens, seq_len: int, batch: int, device: torch.device
) -> dict:
    n_chunks = (len(tokens) - 1) // seq_len
    n_batches = n_chunks // batch
    if n_batches == 0:
        raise ValueError(f"val has {n_chunks} chunks, fewer than one batch of {batch}")
    batches = fixed_eval_batches(tokens, seq_len, batch, n_batches, rank=0, world=1)
    amp = device.type == "cuda"
    model.eval()
    total = 0.0
    for x, y in batches:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            _, loss = model(x.to(device), y.to(device))
        total += float(loss.float().item())
    mean = total / n_batches
    return {
        "val_loss": mean,
        "ppl": math.exp(mean),
        "n_chunks_total": n_chunks,
        "n_chunks_scored": n_batches * batch,
        "n_target_tokens": n_batches * batch * seq_len,
        "batch": batch,
        "seq_len": seq_len,
        "amp": "fp16" if amp else "fp32",
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--ckpt", required=True, type=Path)
    p.add_argument("--data-dir", required=True, type=Path)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--out", type=Path)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)

    ckpt = args.ckpt if is_complete(args.ckpt) else find_latest_complete(args.ckpt)
    if ckpt is None:
        print(f"no complete checkpoint under {args.ckpt}", file=sys.stderr)
        return 1
    cfg = load_config(ckpt / CONFIG_FILE)
    device = torch.device(args.device)
    model = EdgeLMForCausalLM(cfg.model)
    load_weights(model, ckpt / MODEL_FILE)
    model.to(device)
    t0 = time.perf_counter()
    report = full_val_loss(
        model, open_shard(args.data_dir / cfg.data.val_file), cfg.data.seq_len, args.batch, device
    )
    report.update(
        checkpoint=str(ckpt),
        step=read_ckpt_meta(ckpt)["step"],
        split="val",
        seconds=round(time.perf_counter() - t0, 1),
    )
    print(json.dumps(report, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
