"""Model building blocks: RMSNorm, RoPE, attention, causality (P3-AC4, P3-AC7, P3-AC8)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from model_helpers import build_ours, tiny_cfg  # noqa: E402

from edgelm.model.attention import repeat_kv  # noqa: E402
from edgelm.model.normalization import RMSNorm  # noqa: E402
from edgelm.model.rope import RotaryEmbedding, apply_rotary, rope_inv_freq  # noqa: E402


def test_rmsnorm_matches_reference_fp32():
    torch.manual_seed(0)
    norm = RMSNorm(64, eps=1e-5)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(64))
    x = torch.randn(3, 7, 64)
    ref = norm.weight * (x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5))
    assert torch.allclose(norm(x), ref, atol=1e-6, rtol=1e-6)


def test_rmsnorm_matches_hf():
    pytest.importorskip("transformers")
    from transformers.models.llama.modeling_llama import LlamaRMSNorm

    torch.manual_seed(1)
    ours, hf = RMSNorm(64, 1e-5), LlamaRMSNorm(64, eps=1e-5)
    with torch.no_grad():
        w = torch.randn(64)
        ours.weight.copy_(w)
        hf.weight.copy_(w)
    x = torch.randn(2, 5, 64)
    assert torch.equal(ours(x), hf(x))


def test_rmsnorm_dtype_preserved():
    norm = RMSNorm(32).half()
    x = torch.randn(2, 4, 32).half()
    assert norm(x).dtype == torch.float16
    # FP32 weight (autocast keeps parameters FP32): the output is promoted to FP32,
    # which keeps the residual stream in FP32 during mixed-precision training.
    assert RMSNorm(32)(x).dtype == torch.float32


def test_rope_matches_hf_apply_rotary():
    pytest.importorskip("transformers")
    from transformers.models.llama.modeling_llama import (
        LlamaRotaryEmbedding,
        apply_rotary_pos_emb,
    )

    from edgelm.export.hf_config import to_llama_config

    cfg = tiny_cfg(n_kv_heads=2)
    head_dim = cfg.d_model // cfg.n_heads
    rot = RotaryEmbedding(head_dim, cfg.max_seq_len, cfg.rope_theta)
    hf_rot = LlamaRotaryEmbedding(config=to_llama_config(cfg))
    assert torch.equal(rot.inv_freq, hf_rot.inv_freq.float())

    torch.manual_seed(2)
    t = 37
    q = torch.randn(2, cfg.n_heads, t, head_dim)
    k = torch.randn(2, cfg.n_kv_heads, t, head_dim)
    pos = torch.arange(t)[None].expand(2, t)
    hf_cos, hf_sin = hf_rot(q, pos)
    cos, sin = rot(t, dtype=torch.float32)
    assert torch.allclose(cos[None].expand(2, -1, -1), hf_cos, atol=1e-6)
    assert torch.allclose(sin[None].expand(2, -1, -1), hf_sin, atol=1e-6)
    hq, hk = apply_rotary_pos_emb(q, k, hf_cos, hf_sin)
    oq, ok = apply_rotary(q, k, cos, sin)
    assert torch.allclose(oq, hq, atol=1e-6) and torch.allclose(ok, hk, atol=1e-6)


def test_rope_inv_freq_formula():
    inv = rope_inv_freq(64, 10000.0)
    assert inv.shape == (32,)
    assert inv[0] == 1.0
    assert torch.allclose(inv[1], torch.tensor(10000.0 ** (-2 / 64)))


def test_rope_rejects_long_sequences():
    rot = RotaryEmbedding(16, 8)
    with pytest.raises(ValueError, match="max_seq_len"):
        rot(9)


@pytest.mark.parametrize("n_kv_heads", [4, 2, 1])
def test_sdpa_equals_naive(n_kv_heads):
    model = build_ours(tiny_cfg(n_kv_heads=n_kv_heads), seed=3)
    ids = torch.randint(0, 512, (2, 64), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        a, _ = model(ids)
        b, _ = model(ids, naive=True)
    assert (a - b).abs().max().item() < 1e-5


@pytest.mark.parametrize("n_kv_heads", [4, 2])
def test_causality(n_kv_heads):
    model = build_ours(tiny_cfg(n_kv_heads=n_kv_heads), seed=4)
    ids = torch.randint(3, 512, (1, 40), generator=torch.Generator().manual_seed(1))
    changed = ids.clone()
    t = 25
    changed[0, t] = (ids[0, t] + 7) % 512
    with torch.no_grad():
        a, _ = model(ids)
        b, _ = model(changed)
    assert (a[:, :t] - b[:, :t]).abs().max().item() <= 1e-6
    assert (a[:, t:] - b[:, t:]).abs().max().item() > 1e-3


def test_repeat_kv_shapes():
    b, kv, t, hd, n_rep = 2, 3, 5, 4, 4
    x = torch.randn(b, kv, t, hd)
    y = repeat_kv(x, n_rep)
    assert y.shape == (b, kv * n_rep, t, hd)
    for h in range(kv * n_rep):  # query head h reads kv head h // n_rep (HF mapping)
        assert torch.equal(y[:, h], x[:, h // n_rep])
    assert repeat_kv(x, 1) is x


def test_init_scaling():
    cfg = tiny_cfg(n_layers=8, d_model=256, n_heads=4, ffn_dim=512)
    torch.manual_seed(0)
    from edgelm.model.transformer import EdgeLMForCausalLM

    model = EdgeLMForCausalLM(cfg)
    resid = 0.02 / (2 * 8) ** 0.5
    layer = model.model.layers[0]
    assert abs(layer.self_attn.o_proj.weight.std().item() - resid) < 0.15 * resid
    assert abs(layer.mlp.down_proj.weight.std().item() - resid) < 0.15 * resid
    assert abs(layer.self_attn.q_proj.weight.std().item() - 0.02) < 0.15 * 0.02
    assert abs(model.model.embed_tokens.weight.std().item() - 0.02) < 0.05 * 0.02
    assert torch.equal(layer.input_layernorm.weight, torch.ones(256))
    assert model.is_tied


def test_loss_matches_manual_cross_entropy_and_ignores_index():
    model = build_ours(tiny_cfg(), seed=5)
    ids = torch.randint(0, 512, (2, 16), generator=torch.Generator().manual_seed(2))
    targets = ids.roll(-1, dims=1)
    targets[:, -1] = -100
    with torch.no_grad():
        logits, loss = model(ids, targets)
    ref = torch.nn.functional.cross_entropy(
        logits[:, :-1].reshape(-1, 512), targets[:, :-1].reshape(-1)
    )
    assert loss.dtype == torch.float32
    assert torch.allclose(loss, ref, atol=1e-6)


@pytest.mark.gpu
def test_fp16_autocast_forward_backward_100m(configs_dir):
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    from edgelm.model.transformer import EdgeLMForCausalLM
    from edgelm.utils.config import load_config

    cfg = load_config(configs_dir / "edgelm_100m.yaml").model
    model = EdgeLMForCausalLM(cfg).cuda().train()
    ids = torch.randint(3, cfg.vocab_size, (2, cfg.max_seq_len), device="cuda")
    with torch.autocast("cuda", dtype=torch.float16):
        _, loss = model(ids, ids.roll(-1, 1))
    assert loss.dtype == torch.float32 and torch.isfinite(loss)
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
