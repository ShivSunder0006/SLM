"""Logits parity with HF LlamaForCausalLM (P3-AC2, P3-AC3).

Set EDGELM_RESULTS_DIR to also write the measured |Δlogit| to <dir>/phase3_hf_parity*.json.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from model_helpers import TINY_VARIANTS, build_hf, build_ours, tiny_cfg  # noqa: E402

TOL = 1e-4
SEQ_LENS = (1, 17, 128)
_RESULTS: dict[str, dict] = {}


def _ours_into_hf(ours, cfg):
    hf = build_hf(cfg)
    hf.load_state_dict(ours.state_dict(), strict=True)
    return hf


def _logits_diff(ours, hf, ids):
    with torch.no_grad():
        a, _ = ours(ids)
        b = hf(input_ids=ids).logits
    d = (a - b).abs()
    return d.max().item(), d.mean().item()


def _record(key: str, max_d: float, mean_d: float) -> None:
    _RESULTS[key] = {"max_abs_diff": max_d, "mean_abs_diff": mean_d, "tolerance": TOL}
    out = os.environ.get("EDGELM_RESULTS_DIR")
    if out:
        import transformers

        payload = {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "dtype": "float32",
            "device": "cpu",
            "results": _RESULTS,
        }
        Path(out, "phase3_hf_parity.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n"
        )


@pytest.mark.parametrize("seq_len", SEQ_LENS)
@pytest.mark.parametrize("variant", list(TINY_VARIANTS))
def test_logits_parity_tiny(variant, seq_len):
    cfg = tiny_cfg(**TINY_VARIANTS[variant])
    ours = build_ours(cfg, seed=10)
    hf = _ours_into_hf(ours, cfg)
    ids = torch.randint(
        0, cfg.vocab_size, (2, seq_len), generator=torch.Generator().manual_seed(seq_len)
    )
    max_d, mean_d = _logits_diff(ours, hf, ids)
    _record(f"{variant}/T{seq_len}", max_d, mean_d)
    print(f"{variant} T={seq_len}: max|d|={max_d:.3e} mean|d|={mean_d:.3e}")
    assert max_d <= TOL


@pytest.mark.parametrize("variant", list(TINY_VARIANTS))
def test_state_dict_keys_match_hf(variant):
    cfg = tiny_cfg(**TINY_VARIANTS[variant])
    ours = build_ours(cfg)
    hf = build_hf(cfg)
    assert sorted(ours.state_dict()) == sorted(hf.state_dict())
    for k, v in ours.state_dict().items():
        assert v.shape == hf.state_dict()[k].shape, k


@pytest.mark.parametrize("variant", list(TINY_VARIANTS))
def test_hf_state_dict_loads_into_ours(variant):
    cfg = tiny_cfg(**TINY_VARIANTS[variant])
    hf = build_hf(cfg)
    torch.manual_seed(1)
    with torch.no_grad():
        for p in hf.parameters():
            p.normal_(0.0, 0.08)
    from edgelm.model.transformer import EdgeLMForCausalLM

    ours = EdgeLMForCausalLM(cfg).eval()
    ours.load_state_dict(hf.state_dict(), strict=True)
    assert ours.is_tied == cfg.tie_embeddings
    ids = torch.randint(0, cfg.vocab_size, (2, 17), generator=torch.Generator().manual_seed(3))
    max_d, _ = _logits_diff(ours, hf, ids)
    assert max_d <= TOL


def test_hf_tie_matches_ours():
    cfg = tiny_cfg(tie=True)
    hf = build_hf(cfg)
    assert hf.lm_head.weight.data_ptr() == hf.model.embed_tokens.weight.data_ptr()
    assert build_ours(cfg).is_tied
    assert not build_ours(tiny_cfg(tie=False)).is_tied


def test_hf_inv_freq_matches_ours():
    from edgelm.export.hf_config import hf_rope_theta, to_llama_config

    cfg = tiny_cfg(rope_theta=50000.0)
    hf = build_hf(cfg)
    assert hf_rope_theta(to_llama_config(cfg)) == 50000.0
    ours = build_ours(cfg)
    assert torch.equal(ours.model.rotary.inv_freq, hf.model.rotary_emb.inv_freq.float())


def test_to_llama_config_legacy_rope_theta(monkeypatch):
    """Older transformers take rope_theta instead of rope_parameters."""
    import transformers

    from edgelm.export import hf_config

    class LegacyLlamaConfig:
        def __init__(self, rope_theta=10000.0, rope_scaling=None, **kwargs):
            self.rope_theta = rope_theta
            self.kwargs = kwargs

    monkeypatch.setattr(transformers, "LlamaConfig", LegacyLlamaConfig)
    c = hf_config.to_llama_config(tiny_cfg(rope_theta=12345.0))
    assert c.rope_theta == 12345.0 and "rope_parameters" not in c.kwargs
    assert hf_config.hf_rope_theta(c) == 12345.0


def test_parity_detects_interleaved_rope(monkeypatch):
    """Deliberately break RoPE (interleaved pairs instead of rotate_half): parity must fail."""
    from edgelm.model import rope

    def interleaved(x):
        x1, x2 = x[..., ::2], x[..., 1::2]
        return torch.stack((-x2, x1), dim=-1).flatten(-2)

    cfg = tiny_cfg()
    ours = build_ours(cfg, seed=10)
    hf = _ours_into_hf(ours, cfg)
    ids = torch.randint(0, cfg.vocab_size, (2, 17), generator=torch.Generator().manual_seed(17))
    monkeypatch.setattr(rope, "rotate_half", interleaved)
    max_d, _ = _logits_diff(ours, hf, ids)
    assert max_d > 1e-2


@pytest.mark.slow
def test_logits_parity_100m(configs_dir):
    from edgelm.utils.config import load_config

    cfg = load_config(configs_dir / "edgelm_100m.yaml").model
    ours = build_ours(cfg, seed=11)
    hf = _ours_into_hf(ours, cfg)
    ids = torch.randint(0, cfg.vocab_size, (2, 64), generator=torch.Generator().manual_seed(64))
    max_d, mean_d = _logits_diff(ours, hf, ids)
    _record("edgelm_100m/T64", max_d, mean_d)
    print(f"100M T=64: max|d|={max_d:.3e} mean|d|={mean_d:.3e}")
    assert max_d <= TOL
