"""Strict config loading, overrides, validation and config_hash (P1-AC2)."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from edgelm.utils.config import (
    ExperimentConfig,
    config_hash,
    load_config,
    to_dict,
)

EXPERIMENT_SECTIONS = {"model", "data", "train", "log"}


def _experiment_configs(configs_dir: Path) -> list[Path]:
    paths = []
    for path in sorted(configs_dir.glob("*.yaml")):
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and EXPERIMENT_SECTIONS <= set(raw):
            paths.append(path)
    return paths


def test_load_all_configs(configs_dir):
    paths = _experiment_configs(configs_dir)
    names = {p.name for p in paths}
    assert {"edgelm_100m.yaml", "pilot_10m.yaml"} <= names
    for path in paths:
        cfg = load_config(path)
        assert isinstance(cfg, ExperimentConfig)


def test_100m_values_match_spec(configs_dir):
    m = load_config(configs_dir / "edgelm_100m.yaml").model
    assert (m.vocab_size, m.d_model, m.n_layers, m.n_heads, m.n_kv_heads) == (8192, 768, 15, 12, 4)
    assert (m.ffn_dim, m.max_seq_len, m.tie_embeddings) == (2048, 512, True)
    assert (m.rope_theta, m.norm_eps) == (10000.0, 1e-5)


def test_pilot_values_match_spec(configs_dir):
    m = load_config(configs_dir / "pilot_10m.yaml").model
    assert (m.d_model, m.n_layers, m.n_heads, m.n_kv_heads, m.ffn_dim) == (384, 6, 6, 2, 1024)


@pytest.mark.parametrize("section", ["model", "data", "train", "log"])
def test_unknown_key_rejected(base_cfg_dict, write_cfg, section):
    base_cfg_dict[section]["bogus_key"] = 1
    with pytest.raises(ValueError, match=rf"{section}\.bogus_key"):
        load_config(write_cfg(base_cfg_dict))


def test_unknown_top_level_key_rejected(base_cfg_dict, write_cfg):
    base_cfg_dict["optim"] = {}
    with pytest.raises(ValueError, match="optim"):
        load_config(write_cfg(base_cfg_dict))


def test_unknown_override_key_rejected(configs_dir):
    with pytest.raises(ValueError, match=r"train\.lr_max"):
        load_config(configs_dir / "edgelm_100m.yaml", ["train.lr_max=1.0"])


def test_missing_key_rejected(base_cfg_dict, write_cfg):
    del base_cfg_dict["train"]["lr_peak"]
    with pytest.raises(ValueError, match=r"train\.lr_peak"):
        load_config(write_cfg(base_cfg_dict))


def test_missing_section_rejected(base_cfg_dict, write_cfg):
    del base_cfg_dict["log"]
    with pytest.raises(ValueError, match="log"):
        load_config(write_cfg(base_cfg_dict))


def test_missing_key_with_default_uses_default(base_cfg_dict, write_cfg):
    del base_cfg_dict["model"]["init_std"]
    assert load_config(write_cfg(base_cfg_dict)).model.init_std == 0.02


@pytest.mark.parametrize(
    ("dotted", "bad"),
    [
        ("train.micro_batch_size", "32"),
        ("train.micro_batch_size", 32.0),
        ("train.micro_batch_size", True),
        ("train.lr_peak", "fast"),
        ("train.compile", 1),
        ("log.run_name", 5),
        ("train.ckpt_dir", None),
    ],
)
def test_type_validation(base_cfg_dict, write_cfg, dotted, bad):
    section, key = dotted.split(".")
    base_cfg_dict[section][key] = bad
    with pytest.raises(ValueError, match=rf"{section}\.{key}"):
        load_config(write_cfg(base_cfg_dict))


def test_int_accepted_for_float_field(base_cfg_dict, write_cfg):
    base_cfg_dict["train"]["grad_clip"] = 1
    cfg = load_config(write_cfg(base_cfg_dict))
    assert cfg.train.grad_clip == 1.0
    assert isinstance(cfg.train.grad_clip, float)


def test_optional_str_accepts_none_and_str(base_cfg_dict, write_cfg):
    base_cfg_dict["train"]["hub_repo_id"] = "user/edgelm-ckpt"
    assert load_config(write_cfg(base_cfg_dict)).train.hub_repo_id == "user/edgelm-ckpt"
    base_cfg_dict["train"]["hub_repo_id"] = None
    assert load_config(write_cfg(base_cfg_dict)).train.hub_repo_id is None


def test_override_dotted(configs_dir):
    cfg = load_config(configs_dir / "edgelm_100m.yaml", ["train.lr_peak=3e-4"])
    assert cfg.train.lr_peak == pytest.approx(3e-4)
    assert isinstance(cfg.train.lr_peak, float)


def test_override_multiple_and_type_checked(configs_dir):
    path = configs_dir / "edgelm_100m.yaml"
    cfg = load_config(path, ["model.n_layers=13", "train.hub_repo_id=user/repo"])
    assert cfg.model.n_layers == 13
    assert cfg.train.hub_repo_id == "user/repo"
    with pytest.raises(ValueError, match=r"model\.n_layers"):
        load_config(path, ["model.n_layers=13.5"])


def test_scientific_notation_parses_as_float(base_cfg_dict, write_cfg, tmp_path):
    text = (
        yaml.safe_dump(base_cfg_dict, sort_keys=False)
        .replace("lr_peak: 0.0006", "lr_peak: 6e-4")
        .replace("eps: 1.0e-08", "eps: 1e-8")
    )
    assert "lr_peak: 6e-4" in text and "eps: 1e-8" in text
    path = tmp_path / "sci.yaml"
    path.write_text(text, encoding="utf-8")
    cfg = load_config(path)
    assert cfg.train.lr_peak == pytest.approx(6e-4)
    assert cfg.train.eps == pytest.approx(1e-8)


def test_invalid_head_ratio_rejected(configs_dir):
    with pytest.raises(ValueError, match="n_kv_heads"):
        load_config(configs_dir / "edgelm_100m.yaml", ["model.n_kv_heads=5"])


def test_d_model_not_divisible_by_heads_rejected(configs_dir):
    with pytest.raises(ValueError, match="d_model"):
        load_config(configs_dir / "edgelm_100m.yaml", ["model.n_heads=7", "model.n_kv_heads=7"])


def test_invalid_amp_dtype_rejected(configs_dir):
    with pytest.raises(ValueError, match="amp_dtype"):
        load_config(configs_dir / "edgelm_100m.yaml", ["train.amp_dtype=bf16"])


def test_seq_len_above_max_rejected(configs_dir):
    with pytest.raises(ValueError, match="seq_len"):
        load_config(configs_dir / "edgelm_100m.yaml", ["data.seq_len=1024"])


def test_config_is_frozen(configs_dir):
    cfg = load_config(configs_dir / "edgelm_100m.yaml")
    with pytest.raises(AttributeError):
        cfg.train.lr_peak = 1.0  # type: ignore[misc]


def test_to_dict_round_trip(configs_dir):
    d = to_dict(load_config(configs_dir / "edgelm_100m.yaml"))
    assert set(d) == {"model", "data", "train", "log"}
    assert d["model"]["d_model"] == 768


def _reverse_keys(d: dict) -> dict:
    return {k: _reverse_keys(v) if isinstance(v, dict) else v for k, v in reversed(d.items())}


def test_config_hash_stable_across_key_order(base_cfg_dict, write_cfg):
    h1 = config_hash(load_config(write_cfg(base_cfg_dict)))
    reordered = _reverse_keys(base_cfg_dict)
    assert list(reordered) != list(base_cfg_dict)
    h2 = config_hash(load_config(write_cfg(reordered)))
    assert h1 == h2
    assert len(h1) == 64


@pytest.mark.parametrize(
    "override",
    [
        "model.n_layers=14",
        "model.tie_embeddings=false",
        "data.seq_len=256",
        "train.lr_peak=3e-4",
        "train.seed=1",
        "train.total_tokens=2000000000",
    ],
)
def test_config_hash_changes_on_semantic_key(configs_dir, override):
    path = configs_dir / "edgelm_100m.yaml"
    assert config_hash(load_config(path)) != config_hash(load_config(path, [override]))


@pytest.mark.parametrize(
    "override",
    [
        "data.data_dir=/somewhere/else",
        "train.ckpt_dir=/tmp/ckpt",
        "train.hub_repo_id=user/repo",
        "train.max_session_hours=11.5",
        "log.wandb_project=other",
        "log.wandb_entity=team",
        "log.run_name=renamed",
        "log.log_every=1",
        "log.wandb_enabled=false",
    ],
)
def test_config_hash_ignores_paths_and_logging(configs_dir, override):
    path = configs_dir / "edgelm_100m.yaml"
    assert config_hash(load_config(path)) == config_hash(load_config(path, [override]))


def test_config_hash_does_not_mutate_config(configs_dir):
    cfg = load_config(configs_dir / "edgelm_100m.yaml")
    before = copy.deepcopy(to_dict(cfg))
    config_hash(cfg)
    assert to_dict(cfg) == before


def test_data_prep_config_loads(configs_dir):
    from edgelm.utils.config import load_data_prep_config

    cfg = load_data_prep_config(configs_dir / "data_tinystories.yaml")
    assert cfg.files == ("TinyStoriesV2-GPT4-train.txt", "TinyStoriesV2-GPT4-valid.txt")
    assert len(cfg.revision) == 40 and cfg.revision != "PIN_ME"
    assert (cfg.vocab_size, cfg.ngram_n, cfg.contamination_threshold) == (8192, 13, 0.8)
    assert (cfg.val_frac, cfg.test_frac, cfg.tokenizer_sample_frac) == (0.005, 0.005, 0.25)


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        ("bogus", 1, r"data_prep\.bogus"),
        ("files", "train.txt", r"data_prep\.files"),
        ("files", ["a.txt", 3], r"data_prep\.files\[1\]"),
        ("vocab_size", 70000, "vocab_size"),
        ("val_frac", 0.0, "val_frac"),
        ("test_frac", 0.996, "val_frac"),
    ],
)
def test_data_prep_config_rejects_bad_values(configs_dir, tmp_path, key, value, match):
    from edgelm.utils.config import load_data_prep_config

    raw = yaml.safe_load((configs_dir / "data_tinystories.yaml").read_text(encoding="utf-8"))
    raw[key] = value
    path = tmp_path / "d.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        load_data_prep_config(path)
