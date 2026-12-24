"""safetensors I/O (P3-AC6)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from model_helpers import build_ours, tiny_cfg  # noqa: E402
from safetensors import safe_open  # noqa: E402

from edgelm.model.transformer import EdgeLMForCausalLM  # noqa: E402
from edgelm.model.weights_io import load_weights, read_metadata, save_weights  # noqa: E402


def _keys(path):
    with safe_open(str(path), framework="pt") as f:
        return set(f.keys())


@pytest.mark.parametrize("tie", [True, False])
def test_roundtrip_exact(tmp_path, tie):
    cfg = tiny_cfg(tie=tie)
    src = build_ours(cfg, seed=30)
    path = tmp_path / "model.safetensors"
    save_weights(src, path)
    dst = EdgeLMForCausalLM(cfg)
    load_weights(dst, path)
    for (k, a), (k2, b) in zip(src.state_dict().items(), dst.state_dict().items(), strict=True):
        assert k == k2 and torch.equal(a, b), k
    assert dst.is_tied == tie
    ids = torch.randint(0, 512, (1, 9))
    with torch.no_grad():
        assert torch.equal(src(ids)[0], dst.eval()(ids)[0])


def test_tied_file_has_no_lm_head(tmp_path):
    path = tmp_path / "tied.safetensors"
    save_weights(build_ours(tiny_cfg(tie=True)), path)
    keys = _keys(path)
    assert "lm_head.weight" not in keys and "model.embed_tokens.weight" in keys
    meta = read_metadata(path)
    assert meta["format"] == "pt" and '"tie_embeddings": true' in meta["edgelm_config"]


def test_untied_has_lm_head(tmp_path):
    path = tmp_path / "untied.safetensors"
    save_weights(build_ours(tiny_cfg(tie=False)), path)
    assert "lm_head.weight" in _keys(path)


def test_load_reties_embedding(tmp_path):
    path = tmp_path / "tied.safetensors"
    save_weights(build_ours(tiny_cfg(tie=True), seed=31), path)
    model = EdgeLMForCausalLM(tiny_cfg(tie=True))
    load_weights(model, path)
    assert model.lm_head.weight is model.model.embed_tokens.weight
    with torch.no_grad():
        model.model.embed_tokens.weight[0, 0] = 123.0
    assert model.lm_head.weight[0, 0].item() == 123.0


def test_load_rejects_config_mismatch(tmp_path):
    path = tmp_path / "m.safetensors"
    save_weights(build_ours(tiny_cfg(n_kv_heads=2)), path)
    with pytest.raises(ValueError, match="config"):
        load_weights(EdgeLMForCausalLM(tiny_cfg(n_kv_heads=4)), path)
