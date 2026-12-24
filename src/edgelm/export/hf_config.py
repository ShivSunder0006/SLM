"""Map an EdgeLM ``ModelConfig`` to a ``transformers.LlamaConfig`` (used by tests and Phase 9)."""

from __future__ import annotations

import inspect

from edgelm.tokenizer.special_tokens import BOS_ID, EOS_ID, PAD_ID
from edgelm.utils.config import ModelConfig


def to_llama_config(cfg: ModelConfig):
    """Build an equivalent ``LlamaConfig``.

    RoPE theta goes into ``rope_parameters`` on transformers versions that have it (5.x), and
    into ``rope_theta`` on older ones. Requires ``transformers``.
    """
    from transformers import LlamaConfig

    kwargs = dict(
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.d_model,
        intermediate_size=cfg.ffn_dim,
        num_hidden_layers=cfg.n_layers,
        num_attention_heads=cfg.n_heads,
        num_key_value_heads=cfg.n_kv_heads,
        head_dim=cfg.d_model // cfg.n_heads,
        max_position_embeddings=cfg.max_seq_len,
        rms_norm_eps=cfg.norm_eps,
        hidden_act="silu",
        attention_bias=False,
        mlp_bias=False,
        tie_word_embeddings=cfg.tie_embeddings,
        initializer_range=cfg.init_std,
        bos_token_id=BOS_ID,
        eos_token_id=EOS_ID,
        pad_token_id=PAD_ID,
    )
    params = inspect.signature(LlamaConfig.__init__).parameters
    if "rope_parameters" in params:
        kwargs["rope_parameters"] = {"rope_type": "default", "rope_theta": float(cfg.rope_theta)}
    else:
        kwargs["rope_theta"] = float(cfg.rope_theta)
        kwargs["rope_scaling"] = None
    return LlamaConfig(**kwargs)


def hf_rope_theta(llama_config) -> float:
    """RoPE theta of a ``LlamaConfig``, whichever transformers layout it uses."""
    rp = getattr(llama_config, "rope_parameters", None)
    if isinstance(rp, dict) and "rope_theta" in rp:
        return float(rp["rope_theta"])
    return float(llama_config.rope_theta)
