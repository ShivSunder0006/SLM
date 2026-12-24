"""Tiny model configs and HF builders shared by the Phase 3 tests."""

from __future__ import annotations

from edgelm.utils.config import ModelConfig


def tiny_cfg(n_kv_heads: int = 2, tie: bool = True, **kw) -> ModelConfig:
    """d=128, L=2, H=4, ffn=256, vocab=512, ctx=128 (roadmap Phase 3 parity configs)."""
    base = dict(
        vocab_size=512,
        d_model=128,
        n_layers=2,
        n_heads=4,
        n_kv_heads=n_kv_heads,
        ffn_dim=256,
        max_seq_len=128,
        rope_theta=10000.0,
        norm_eps=1e-5,
        tie_embeddings=tie,
        init_std=0.02,
    )
    base.update(kw)
    return ModelConfig(**base)


TINY_VARIANTS = {
    "gqa_tied": dict(n_kv_heads=2, tie=True),
    "gqa_untied": dict(n_kv_heads=2, tie=False),
    "mha_tied": dict(n_kv_heads=4, tie=True),
    "mha_untied": dict(n_kv_heads=4, tie=False),
}


def build_ours(cfg: ModelConfig, seed: int = 0):
    import torch

    from edgelm.model.transformer import EdgeLMForCausalLM

    torch.manual_seed(seed)
    model = EdgeLMForCausalLM(cfg).eval()
    # Spread the weights so parity is tested on non-trivial values (init_std=0.02 is tiny).
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("layernorm.weight") or name == "model.norm.weight":
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            else:
                p.normal_(0.0, 0.08)
    return model


def build_hf(cfg: ModelConfig):
    """HF LlamaForCausalLM with eager attention, for parity tests."""
    from transformers import LlamaForCausalLM

    from edgelm.export.hf_config import to_llama_config

    hf_cfg = to_llama_config(cfg)
    try:
        model = LlamaForCausalLM._from_config(hf_cfg, attn_implementation="eager")
    except TypeError:  # very old transformers
        hf_cfg._attn_implementation = "eager"
        model = LlamaForCausalLM(hf_cfg)
    return model.eval()
