"""P9-AC2 logic: GGUF metadata expectations for the 100M config (no GGUF file needed)."""

from __future__ import annotations

from pathlib import Path

from edgelm.export.gguf_checks import check_metadata, expected_metadata
from edgelm.utils.config import load_config

REPO = Path(__file__).resolve().parents[1]


def _cfg():
    return load_config(REPO / "configs/edgelm_100m.yaml").model


def _good_meta(cfg):
    meta = dict(expected_metadata(cfg))
    meta["__tensors__"] = ["token_embd.weight", "output_norm.weight", "blk.0.attn_q.weight"]
    return meta


def test_spec_values_for_the_100m():
    e = expected_metadata(_cfg())
    assert e["llama.context_length"] == 512 and e["llama.embedding_length"] == 768
    assert e["llama.block_count"] == 15 and e["llama.attention.head_count"] == 12
    assert e["llama.attention.head_count_kv"] == 4 and e["tokenizer.ggml.tokens"] == 8192
    assert e["llama.rope.freq_base"] == 10000.0
    assert e["llama.attention.layer_norm_rms_epsilon"] == 1e-5
    assert (e["tokenizer.ggml.model"], e["tokenizer.ggml.pre"]) == ("gpt2", "gpt-2")
    assert (e["tokenizer.ggml.bos_token_id"], e["tokenizer.ggml.eos_token_id"]) == (0, 1)
    assert e["tokenizer.ggml.add_bos_token"] is True


def test_check_metadata_reports_each_mismatch():
    cfg = _cfg()
    assert check_metadata(_good_meta(cfg), cfg) == []
    bad = _good_meta(cfg)
    bad["llama.attention.head_count_kv"] = 12
    bad["tokenizer.ggml.pre"] = "default"
    bad["llama.rope.freq_base"] = 10000.5
    bad["__tensors__"] = [*bad["__tensors__"], "output.weight"]
    errs = check_metadata(bad, cfg)
    assert len(errs) == 4 and any("output.weight" in e for e in errs)
    missing = _good_meta(cfg)
    del missing["tokenizer.ggml.add_bos_token"]
    assert check_metadata(missing, cfg) == ["tokenizer.ggml.add_bos_token: expected True, got None"]
