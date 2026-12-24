"""Parameter counts (P3-AC1): analytic == counted == docs/architecture_spec.md."""

from __future__ import annotations

import dataclasses

import pytest

from edgelm.model.param_count import analytic_param_count
from edgelm.utils.config import load_config

PROXY = ["model.d_model=384", "model.n_heads=6", "model.ffn_dim=1024"]
CASES = {
    "100m_tied": ("edgelm_100m.yaml", [], True, 100_687_104),
    "100m_untied": ("edgelm_100m.yaml", [], False, 106_978_560),
    "mha13_tied": (
        "edgelm_100m.yaml",
        ["model.n_layers=13", "model.n_kv_heads=12"],
        True,
        98_324_736,
    ),
    "mha13_untied": (
        "edgelm_100m.yaml",
        ["model.n_layers=13", "model.n_kv_heads=12"],
        False,
        104_616_192,
    ),
    "pilot": ("pilot_10m.yaml", [], True, 12_587_904),
    "proxy_gqa": (
        "pilot_10m.yaml",
        [*PROXY, "model.n_layers=9", "model.n_kv_heads=2"],
        True,
        17_308_800,
    ),
    "proxy_mha": (
        "pilot_10m.yaml",
        [*PROXY, "model.n_layers=8", "model.n_kv_heads=6"],
        True,
        17_308_032,
    ),
}


def _cfg(configs_dir, name):
    file, overrides, tie, _ = CASES[name]
    cfg = load_config(configs_dir / file, overrides).model
    return dataclasses.replace(cfg, tie_embeddings=tie)


@pytest.mark.parametrize("name", list(CASES))
def test_analytic_counts(configs_dir, name):
    assert analytic_param_count(_cfg(configs_dir, name))["total"] == CASES[name][3]


def test_100m_tied(configs_dir):
    assert analytic_param_count(_cfg(configs_dir, "100m_tied"))["total"] == 100_687_104


def test_100m_untied(configs_dir):
    assert analytic_param_count(_cfg(configs_dir, "100m_untied"))["total"] == 106_978_560


def test_mha13_tied(configs_dir):
    assert analytic_param_count(_cfg(configs_dir, "mha13_tied"))["total"] == 98_324_736


def test_pilot(configs_dir):
    assert analytic_param_count(_cfg(configs_dir, "pilot"))["total"] == 12_587_904


def test_proxy_gqa(configs_dir):
    assert analytic_param_count(_cfg(configs_dir, "proxy_gqa"))["total"] == 17_308_800


def test_proxy_mha(configs_dir):
    assert analytic_param_count(_cfg(configs_dir, "proxy_mha"))["total"] == 17_308_032


def test_breakdown_100m(configs_dir):
    a = analytic_param_count(_cfg(configs_dir, "100m_tied"))
    assert a["per_layer"] == 6_292_992
    assert a["embedding"] == 6_291_456
    assert a["non_embedding"] == 15 * 6_292_992 + 768
    assert a["lm_head_extra"] == 0
    assert analytic_param_count(_cfg(configs_dir, "100m_untied"))["lm_head_extra"] == 6_291_456


@pytest.mark.parametrize("name", list(CASES))
def test_analytic_equals_counted(configs_dir, name):
    torch = pytest.importorskip("torch")
    from edgelm.model.param_count import count_unique_parameters
    from edgelm.model.transformer import EdgeLMForCausalLM

    cfg = _cfg(configs_dir, name)
    with torch.device("meta"):
        model = EdgeLMForCausalLM(cfg)
    assert model.is_tied == cfg.tie_embeddings
    assert count_unique_parameters(model) == analytic_param_count(cfg)["total"] == CASES[name][3]
