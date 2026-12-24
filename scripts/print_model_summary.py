"""Print per-module parameter counts and totals for a model config.

Usage:
  python scripts/print_model_summary.py --config configs/edgelm_100m.yaml [--untied]
      [--override model.n_layers=13 ...]

The model is built on the meta device, so even large configs need no memory.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

import torch

from edgelm.model.param_count import analytic_param_count, count_unique_parameters
from edgelm.model.transformer import EdgeLMForCausalLM
from edgelm.utils.config import load_config


def _n(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--untied", action="store_true", help="report the untied variant")
    p.add_argument("--override", action="append", default=[], help="dotted override, repeatable")
    args = p.parse_args(argv)

    cfg = load_config(args.config, args.override).model
    if args.untied:
        cfg = dataclasses.replace(cfg, tie_embeddings=False)
    with torch.device("meta"):
        model = EdgeLMForCausalLM(cfg)

    layer = model.model.layers[0]
    rows = [
        ("model.embed_tokens", _n(model.model.embed_tokens)),
        ("  layer.input_layernorm", _n(layer.input_layernorm)),
        ("  layer.self_attn.q_proj", _n(layer.self_attn.q_proj)),
        ("  layer.self_attn.k_proj", _n(layer.self_attn.k_proj)),
        ("  layer.self_attn.v_proj", _n(layer.self_attn.v_proj)),
        ("  layer.self_attn.o_proj", _n(layer.self_attn.o_proj)),
        ("  layer.post_attention_layernorm", _n(layer.post_attention_layernorm)),
        ("  layer.mlp.gate_proj", _n(layer.mlp.gate_proj)),
        ("  layer.mlp.up_proj", _n(layer.mlp.up_proj)),
        ("  layer.mlp.down_proj", _n(layer.mlp.down_proj)),
        ("model.layers[i] (each)", _n(layer)),
        (f"model.layers (x{cfg.n_layers})", _n(model.model.layers)),
        ("model.norm", _n(model.model.norm)),
        (
            "lm_head" + (" (tied: shares embed_tokens)" if model.is_tied else ""),
            0 if model.is_tied else _n(model.lm_head),
        ),
    ]
    a = analytic_param_count(cfg)
    counted = count_unique_parameters(model)

    print(f"config: {args.config}  tied={model.is_tied}")
    print(
        f"d_model={cfg.d_model} n_layers={cfg.n_layers} n_heads={cfg.n_heads} "
        f"n_kv_heads={cfg.n_kv_heads} head_dim={cfg.d_model // cfg.n_heads} ffn_dim={cfg.ffn_dim} "
        f"vocab={cfg.vocab_size} ctx={cfg.max_seq_len}"
    )
    width = max(len(r[0]) for r in rows) + 2
    for name, n in rows:
        print(f"{name:<{width}}{n:>15,}")
    print("-" * (width + 15))
    print(f"{'total (counted, unique)':<{width}}{counted:>15,}")
    print(f"{'total (analytic)':<{width}}{a['total']:>15,}")
    print(f"{'non-embedding':<{width}}{a['non_embedding']:>15,}")
    if counted != a["total"]:
        print("MISMATCH between analytic and counted totals")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
