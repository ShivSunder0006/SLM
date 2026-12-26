"""GGUF metadata checks (Phase 9 step 4, P9-AC2), read with the pinned ``gguf-py``.

``gguf`` comes from ``third_party/llama.cpp/gguf-py`` (installed in the converter venv, or put
on ``sys.path`` by ``import_gguf``), so the reader matches the pinned writer.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

from edgelm.tokenizer.special_tokens import BOS_ID, EOS_ID
from edgelm.utils.config import ModelConfig

REPO = Path(__file__).resolve().parents[3]


def import_gguf():
    try:
        import gguf
    except ImportError:
        sys.path.insert(0, str(REPO / "third_party" / "llama.cpp" / "gguf-py"))
        import gguf
    return gguf


def read_gguf_metadata(path: str | Path) -> dict:
    """Scalar and string fields (arrays reduced to their length) plus the tensor names."""
    gguf = import_gguf()
    r = gguf.GGUFReader(str(path))
    meta: dict = {}
    for key, field in r.fields.items():
        if key.startswith("GGUF."):
            continue
        val = field.contents()
        is_array = isinstance(val, (list, tuple)) or getattr(val, "ndim", 0) > 0
        meta[key] = len(val) if is_array else (val.item() if hasattr(val, "item") else val)
    meta["__tensors__"] = sorted(t.name for t in r.tensors)
    return meta


def expected_metadata(cfg: ModelConfig) -> dict:
    return {
        "general.architecture": "llama",
        "llama.context_length": cfg.max_seq_len,
        "llama.embedding_length": cfg.d_model,
        "llama.block_count": cfg.n_layers,
        "llama.attention.head_count": cfg.n_heads,
        "llama.attention.head_count_kv": cfg.n_kv_heads,
        "llama.feed_forward_length": cfg.ffn_dim,
        "llama.rope.freq_base": float(cfg.rope_theta),
        "llama.attention.layer_norm_rms_epsilon": float(cfg.norm_eps),
        "tokenizer.ggml.tokens": cfg.vocab_size,  # array length
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "gpt-2",
        "tokenizer.ggml.bos_token_id": BOS_ID,
        "tokenizer.ggml.eos_token_id": EOS_ID,
        "tokenizer.ggml.add_bos_token": True,
    }


def check_metadata(meta: dict, cfg: ModelConfig) -> list[str]:
    """Mismatches (empty when every assertion holds)."""
    errs = []
    for key, want in expected_metadata(cfg).items():
        got = meta.get(key)
        if isinstance(want, float):
            ok = isinstance(got, (int, float)) and math.isclose(got, want, rel_tol=1e-6)
        else:
            ok = got == want
        if not ok:
            errs.append(f"{key}: expected {want!r}, got {got!r}")
    if cfg.tie_embeddings and "output.weight" in meta["__tensors__"]:
        errs.append("output.weight present although the embeddings are tied")
    if not cfg.tie_embeddings and "output.weight" not in meta["__tensors__"]:
        errs.append("output.weight missing although the embeddings are untied")
    return errs


def assert_metadata(path: str | Path, cfg: ModelConfig) -> dict:
    meta = read_gguf_metadata(path)
    errs = check_metadata(meta, cfg)
    if errs:
        raise AssertionError("GGUF metadata mismatch:\n  " + "\n  ".join(errs))
    return meta
