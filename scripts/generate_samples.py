"""Generate fixed-seed story continuations from a training checkpoint.

    python scripts/generate_samples.py --ckpt /kaggle/working/ckpt_pilot \\
        --tokenizer-dir <data_dir>/tokenizer --out /kaggle/working/results/pilot_samples.json

``--ckpt`` is a ``step_<N>`` dir or a checkpoint root (the newest complete one is used). For each
seed ``i`` it uses prompt ``i`` (cycling) and writes one greedy and one sampled continuation
(temperature 0.8, top-k 40, ``torch.Generator`` seeded with ``i``): 5 seeds give 10 samples.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer

from edgelm.inference.generate import generate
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

DEFAULT_PROMPTS = (
    "Once upon a time, there was a little girl named Lily.",
    "One day, Tom went to the park with his dog.",
    "The sun was shining and the birds were singing.",
    "Max had a big red ball. He loved to",
    "In a small house near the forest, there lived",
)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--ckpt", required=True, type=Path)
    p.add_argument("--tokenizer-dir", required=True, type=Path)
    p.add_argument("--seeds", default="0,1,2,3,4")
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--prompts-file", type=Path, help="one prompt per line")
    p.add_argument("--out", type=Path)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)

    ckpt = args.ckpt if is_complete(args.ckpt) else find_latest_complete(args.ckpt)
    if ckpt is None:
        print(f"no complete checkpoint under {args.ckpt}", file=sys.stderr)
        return 1
    cfg = load_config(ckpt / CONFIG_FILE)
    model = EdgeLMForCausalLM(cfg.model)
    load_weights(model, ckpt / MODEL_FILE)
    model = model.to(args.device).eval()
    tok = Tokenizer.from_file(str(args.tokenizer_dir / "tokenizer.json"))
    prompts = (
        [
            ln.strip()
            for ln in args.prompts_file.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        if args.prompts_file
        else list(DEFAULT_PROMPTS)
    )

    samples = []
    for i, seed in enumerate(int(s) for s in args.seeds.split(",")):
        prompt = prompts[i % len(prompts)]
        ids = torch.tensor([tok.encode(prompt).ids], device=args.device)  # BOS from post-processor
        for mode in ("greedy", "sample"):
            gen = torch.Generator(device=args.device).manual_seed(seed)
            out = generate(
                model,
                ids,
                args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                generator=gen,
                greedy=mode == "greedy",
            )
            new_ids = out[0, ids.shape[1] :].tolist()
            samples.append(
                {
                    "seed": seed,
                    "mode": mode,
                    "temperature": None if mode == "greedy" else args.temperature,
                    "top_k": None if mode == "greedy" else args.top_k,
                    "prompt": prompt,
                    "continuation": tok.decode(new_ids, skip_special_tokens=True),
                    "n_new_tokens": len(new_ids),
                    "ended_with_eos": bool(new_ids) and new_ids[-1] == 1,
                }
            )
    result = {
        "checkpoint": str(ckpt),
        "step": read_ckpt_meta(ckpt)["step"],
        "max_new_tokens": args.max_new_tokens,
        "samples": samples,
    }
    for s in samples:
        print(f"--- seed {s['seed']} {s['mode']}\n{s['prompt']}{s['continuation']}\n")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
