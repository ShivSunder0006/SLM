"""A random-init checkpoint for Phase 9 Part A (export pipeline dry run; no training).

    python scripts/make_random_checkpoint.py --size tiny --out build/parta/tiny
    python scripts/make_random_checkpoint.py --size 100m --out build/parta/100m

``tiny`` is d=256, L=2, ffn=768 with the 100M's vocab (8192), heads 4 / KV 2; ``100m`` is
``configs/edgelm_100m.yaml`` unchanged. Weights use the model's own init with a fixed seed.
Writes ``<out>/step_0/`` with config.yaml, model.safetensors, meta.json and COMPLETE.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml

from edgelm.model.transformer import EdgeLMForCausalLM
from edgelm.model.weights_io import save_weights
from edgelm.training.checkpoint import _write_complete
from edgelm.utils.config import load_config

REPO = Path(__file__).resolve().parents[1]
TINY = {"d_model": 256, "n_layers": 2, "n_heads": 4, "n_kv_heads": 2, "ffn_dim": 768}


def make(size: str, out: Path, seed: int = 0) -> Path:
    cfg = yaml.safe_load((REPO / "configs/edgelm_100m.yaml").read_text(encoding="utf-8"))
    if size == "tiny":
        cfg["model"].update(TINY)
    d = out / "step_0"
    d.mkdir(parents=True, exist_ok=False)
    (d / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    torch.manual_seed(seed)
    model = EdgeLMForCausalLM(load_config(d / "config.yaml").model)
    save_weights(model, d / "model.safetensors")
    meta = {"step": 0, "tokens_seen": 0, "note": f"random init, seed {seed}, Phase 9 Part A"}
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    _write_complete(d, 0)
    n = sum(p.numel() for p in model.parameters())
    print(f"{size}: {n:,} params -> {d}")
    return d


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--size", choices=("tiny", "100m"), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    make(a.size, a.out, a.seed)


if __name__ == "__main__":
    main()
