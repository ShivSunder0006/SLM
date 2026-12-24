"""Analytic and counted parameter totals (docs/architecture_spec.md §2)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from edgelm.utils.config import ModelConfig

if TYPE_CHECKING:  # torch is only needed to count a built model
    from torch import nn


def analytic_param_count(cfg: ModelConfig) -> dict[str, int]:
    """Exact parameter counts from the config.

    ``per_layer = 2·d·d + 2·d·kv + 3·d·ffn + 2·d`` with ``kv = n_kv_heads · head_dim``.
    ``total`` counts a tied embedding/lm_head once; ``lm_head_extra`` is 0 when tied.
    """
    d, ffn = cfg.d_model, cfg.ffn_dim
    head_dim = d // cfg.n_heads
    q_dim = cfg.n_heads * head_dim
    kv = cfg.n_kv_heads * head_dim
    per_layer = d * q_dim + 2 * d * kv + q_dim * d + 3 * d * ffn + 2 * d
    embedding = cfg.vocab_size * d
    non_embedding = cfg.n_layers * per_layer + d  # + final norm
    lm_head_extra = 0 if cfg.tie_embeddings else cfg.vocab_size * d
    return {
        "total": embedding + non_embedding + lm_head_extra,
        "embedding": embedding,
        "non_embedding": non_embedding,
        "per_layer": per_layer,
        "lm_head_extra": lm_head_extra,
    }


def count_unique_parameters(model: nn.Module) -> int:
    """Sum of parameter sizes, each shared (tied) Parameter counted once.

    Dedupes by Parameter identity rather than ``data_ptr`` so it also works on the meta device,
    where every ``data_ptr`` is 0.
    """
    seen: set[int] = set()
    total = 0
    for _, p in model.named_parameters(remove_duplicate=False):
        if id(p) not in seen:
            seen.add(id(p))
            total += p.numel()
    return total
