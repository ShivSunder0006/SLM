"""Strict YAML experiment configs loaded into frozen dataclasses.

Rules:
- Top-level keys are exactly {model, data, train, log}.
- Unknown keys, missing required keys and wrong types are ``ValueError`` naming the dotted key.
- int fields reject bool/float/str; float fields accept int; bool fields accept only bool.
- Overrides are ``"section.key=value"`` strings, the value parsed as YAML.
- ``config_hash`` covers semantic keys only (see ``HASH_EXCLUDED``).

YAML note: PyYAML implements YAML 1.1, where ``6e-4`` (no dot) is a *string*. We use a loader
with a YAML 1.2-style float resolver so scientific notation parses as float everywhere.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import types
import typing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

__all__ = [
    "ModelConfig",
    "DataConfig",
    "TrainConfig",
    "LogConfig",
    "ExperimentConfig",
    "DataPrepConfig",
    "HASH_EXCLUDED",
    "load_config",
    "load_data_prep_config",
    "config_hash",
    "to_dict",
]

AMP_DTYPES = ("fp16", "fp32")

# Dotted keys (or whole sections) excluded from config_hash: paths, logging, session limits.
HASH_EXCLUDED: tuple[str, ...] = (
    "data.data_dir",
    "train.ckpt_dir",
    "train.hub_repo_id",
    "train.max_session_hours",
    "log",
)


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    ffn_dim: int
    max_seq_len: int
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    tie_embeddings: bool = True
    init_std: float = 0.02


@dataclass(frozen=True)
class DataConfig:
    data_dir: str
    seq_len: int
    train_file: str = "train.bin"
    val_file: str = "val.bin"
    test_file: str = "test.bin"
    meta_file: str = "meta.json"


@dataclass(frozen=True)
class TrainConfig:
    seed: int
    micro_batch_size: int
    grad_accum_steps: int
    total_tokens: int
    lr_peak: float
    lr_min: float
    warmup_steps: int
    weight_decay: float
    beta1: float
    beta2: float
    eps: float
    grad_clip: float
    amp_dtype: str
    compile: bool
    eval_every: int
    eval_batches: int
    ckpt_every: int
    keep_local_ckpts: int
    ckpt_dir: str
    hub_repo_id: str | None
    max_session_hours: float


@dataclass(frozen=True)
class LogConfig:
    wandb_project: str
    wandb_entity: str | None
    run_name: str
    log_every: int
    wandb_enabled: bool = True


@dataclass(frozen=True)
class ExperimentConfig:
    model: ModelConfig
    data: DataConfig
    train: TrainConfig
    log: LogConfig


@dataclass(frozen=True)
class DataPrepConfig:
    """Flat schema of ``configs/data_tinystories.yaml`` (Phase 2 data preparation)."""

    hf_repo: str
    files: tuple[str, ...]
    revision: str
    val_frac: float
    test_frac: float
    vocab_size: int
    tokenizer_sample_frac: float
    shuffle_seed: int
    ngram_n: int
    contamination_threshold: float
    min_chars: int = 50
    max_chars_quantile: float = 0.999
    max_charset_drop_frac: float = 0.01
    tokenizer_min_frequency: int = 2
    model_max_length: int = 512


_SECTIONS: dict[str, type] = {
    "model": ModelConfig,
    "data": DataConfig,
    "train": TrainConfig,
    "log": LogConfig,
}


# --------------------------------------------------------------------------- YAML loading


class _YamlLoader(yaml.SafeLoader):
    """SafeLoader that resolves YAML 1.2-style floats such as ``6e-4`` and ``1e-8``."""


_YamlLoader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(
        r"""^(?:
            [-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+]?[0-9]+)?
          | [-+]?(?:[0-9][0-9_]*)(?:[eE][-+]?[0-9]+)
          | \.[0-9_]+(?:[eE][-+]?[0-9]+)?
          | [-+]?\.(?:inf|Inf|INF)
          | \.(?:nan|NaN|NAN)
        )$""",
        re.X,
    ),
    list("-+0123456789."),
)


def _yaml_load(text: str) -> Any:
    return yaml.load(text, Loader=_YamlLoader)  # SafeLoader subclass: no arbitrary objects


# --------------------------------------------------------------------------- strict build


def _type_name(tp: Any) -> str:
    return getattr(tp, "__name__", str(tp))


def _coerce(value: Any, tp: Any, key: str) -> Any:
    """Return ``value`` checked against annotation ``tp`` (int -> float widening allowed)."""
    origin = typing.get_origin(tp)
    if origin is typing.Union or origin is types.UnionType:
        args = typing.get_args(tp)
        if value is None and type(None) in args:
            return None
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) != 1:
            raise TypeError(f"unsupported annotation for {key}: {tp}")
        tp = non_none[0]

    if typing.get_origin(tp) is tuple:
        args = typing.get_args(tp)
        if len(args) != 2 or args[1] is not Ellipsis:
            raise TypeError(f"unsupported annotation for {key}: {tp}")
        if not isinstance(value, (list, tuple)):
            raise ValueError(
                f"config key '{key}' must be a list, got {type(value).__name__} {value!r}"
            )
        return tuple(_coerce(v, args[0], f"{key}[{i}]") for i, v in enumerate(value))

    ok: bool
    if tp is bool:
        ok = isinstance(value, bool)
    elif tp is int:
        ok = isinstance(value, int) and not isinstance(value, bool)
    elif tp is float:
        ok = isinstance(value, (int, float)) and not isinstance(value, bool)
        if ok:
            value = float(value)
    elif tp is str:
        ok = isinstance(value, str)
    else:
        raise TypeError(f"unsupported annotation for {key}: {tp}")

    if not ok:
        raise ValueError(
            f"config key '{key}' must be {_type_name(tp)}, got {type(value).__name__} {value!r}"
        )
    return value


def _build(cls: type, data: Any, prefix: str) -> Any:
    if not isinstance(data, dict):
        raise ValueError(f"config section '{prefix}' must be a mapping, got {type(data).__name__}")
    hints = typing.get_type_hints(cls)
    fields = {f.name: f for f in dataclasses.fields(cls)}

    unknown = sorted(set(data) - set(fields))
    if unknown:
        raise ValueError(f"unknown config key '{prefix}.{unknown[0]}'")

    kwargs: dict[str, Any] = {}
    for name, f in fields.items():
        key = f"{prefix}.{name}"
        if name not in data:
            has_default = (
                f.default is not dataclasses.MISSING or f.default_factory is not dataclasses.MISSING
            )
            if not has_default:
                raise ValueError(f"missing config key '{key}'")
            continue
        kwargs[name] = _coerce(data[name], hints[name], key)
    return cls(**kwargs)


def _apply_override(raw: dict[str, Any], override: str) -> None:
    if "=" not in override:
        raise ValueError(f"override '{override}' must look like 'section.key=value'")
    dotted, value_text = override.split("=", 1)
    parts = dotted.strip().split(".")
    if len(parts) != 2:
        raise ValueError(f"override key '{dotted}' must be 'section.key'")
    section, name = parts
    if section not in _SECTIONS:
        raise ValueError(f"unknown config key '{section}' in override '{override}'")
    if name not in {f.name for f in dataclasses.fields(_SECTIONS[section])}:
        raise ValueError(f"unknown config key '{section}.{name}' in override '{override}'")
    raw.setdefault(section, {})
    if not isinstance(raw[section], dict):
        raise ValueError(f"config section '{section}' must be a mapping")
    raw[section][name] = _yaml_load(value_text)


def _validate(cfg: ExperimentConfig) -> None:
    m = cfg.model
    if m.n_heads <= 0 or m.n_kv_heads <= 0:
        raise ValueError("model.n_heads and model.n_kv_heads must be positive")
    if m.d_model % m.n_heads != 0:
        raise ValueError(
            f"model.d_model ({m.d_model}) must be divisible by model.n_heads ({m.n_heads})"
        )
    if m.n_heads % m.n_kv_heads != 0:
        raise ValueError(
            f"model.n_heads ({m.n_heads}) must be divisible by model.n_kv_heads ({m.n_kv_heads})"
        )
    if cfg.train.amp_dtype not in AMP_DTYPES:
        raise ValueError(
            f"train.amp_dtype must be one of {AMP_DTYPES}, got {cfg.train.amp_dtype!r}"
        )
    if cfg.data.seq_len > m.max_seq_len:
        raise ValueError(
            f"data.seq_len ({cfg.data.seq_len}) exceeds model.max_seq_len ({m.max_seq_len})"
        )


# --------------------------------------------------------------------------- public API


def load_config(path: str | Path, overrides: list[str] | None = None) -> ExperimentConfig:
    """Load a strict experiment config from YAML, applying dotted ``overrides`` in order."""
    raw = _yaml_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"config file '{path}' must contain a mapping at top level")

    unknown = sorted(set(raw) - set(_SECTIONS))
    if unknown:
        raise ValueError(f"unknown config key '{unknown[0]}'")
    missing = [s for s in _SECTIONS if s not in raw]
    if missing:
        raise ValueError(f"missing config key '{missing[0]}'")

    for override in overrides or []:
        _apply_override(raw, override)

    cfg = ExperimentConfig(
        **{name: _build(cls, raw[name], name) for name, cls in _SECTIONS.items()}
    )
    _validate(cfg)
    return cfg


def load_data_prep_config(path: str | Path) -> DataPrepConfig:
    """Load the strict, flat data-preparation config (unknown/missing keys -> ValueError)."""
    raw = _yaml_load(Path(path).read_text(encoding="utf-8"))
    cfg = _build(DataPrepConfig, raw, "data_prep")
    if not (cfg.val_frac > 0 and cfg.test_frac > 0 and cfg.val_frac + cfg.test_frac < 1):
        raise ValueError("data_prep.val_frac and data_prep.test_frac must be > 0 and sum to < 1")
    if not 0 < cfg.tokenizer_sample_frac <= 1:
        raise ValueError("data_prep.tokenizer_sample_frac must be in (0, 1]")
    if not 0 < cfg.contamination_threshold <= 1:
        raise ValueError("data_prep.contamination_threshold must be in (0, 1]")
    if not 0 < cfg.max_chars_quantile <= 1:
        raise ValueError("data_prep.max_chars_quantile must be in (0, 1]")
    if not 3 < cfg.vocab_size <= 65536:
        raise ValueError("data_prep.vocab_size must be in (3, 65536] (uint16 shards)")
    if cfg.ngram_n < 1 or cfg.min_chars < 0:
        raise ValueError("data_prep.ngram_n must be >= 1 and data_prep.min_chars >= 0")
    if not cfg.files:
        raise ValueError("data_prep.files must not be empty")
    return cfg


def to_dict(cfg: Any) -> dict[str, Any]:
    """Plain nested dict of the config."""
    return dataclasses.asdict(cfg)


def config_hash(cfg: ExperimentConfig) -> str:
    """SHA-256 hex digest of the canonical JSON of semantic keys (``HASH_EXCLUDED`` removed)."""
    d = to_dict(cfg)
    for dotted in HASH_EXCLUDED:
        if "." in dotted:
            section, name = dotted.split(".", 1)
            d[section].pop(name, None)
        else:
            d.pop(dotted, None)
    canonical = json.dumps(d, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
