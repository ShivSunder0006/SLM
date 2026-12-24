"""Shared fixtures. Tests must never touch the network."""

from __future__ import annotations

import socket
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml
from synthetic import make_story

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any test that opens a network connection."""

    def _blocked(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("network access is disabled in tests")

    monkeypatch.setattr(socket.socket, "connect", _blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", _blocked)
    monkeypatch.setattr(socket, "create_connection", _blocked)


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture
def configs_dir() -> Path:
    return REPO_ROOT / "configs"


@pytest.fixture
def base_cfg_dict(configs_dir: Path) -> dict[str, Any]:
    """The 100M config as a plain dict (a fresh copy per test)."""
    return yaml.safe_load((configs_dir / "edgelm_100m.yaml").read_text(encoding="utf-8"))


@pytest.fixture
def synthetic_raw_dir(tmp_path: Path) -> Path:
    """Two raw TinyStories-format files: ~600 stories incl. duplicates, a non-ASCII story,
    too-short stories and mojibake."""
    import random

    rng = random.Random(0)
    stories = [make_story(rng) for _ in range(600)]
    stories[10] = "Too short."
    stories[20] = stories[5].upper()  # exact dup after lowercasing
    stories[30] = stories[6]  # exact dup
    stories[40] = "A caf\u00e9 story " + stories[40]  # non-ASCII after mapping -> dropped
    stories[50] = stories[50].replace(".", "\u00e2\u20ac\u2122", 1)  # mojibake apostrophe
    raw = tmp_path / "raw"
    raw.mkdir()
    for name, part in (("train.txt", stories[:550]), ("valid.txt", stories[550:])):
        text = "".join(f"{s}  \n<|endoftext|>\n" for s in part)
        (raw / name).write_text(text, encoding="utf-8", newline="")
    return raw


@pytest.fixture
def tiny_prep_cfg():
    """DataPrepConfig for the synthetic corpus (bigger eval fractions, small vocab)."""
    from edgelm.utils.config import DataPrepConfig

    return DataPrepConfig(
        hf_repo="local/synthetic",
        files=("train.txt", "valid.txt"),
        revision="0" * 40,
        val_frac=0.05,
        test_frac=0.05,
        vocab_size=400,
        tokenizer_sample_frac=0.5,
        shuffle_seed=1234,
        ngram_n=13,
        contamination_threshold=0.8,
        min_chars=50,
        max_chars_quantile=1.0,
        max_charset_drop_frac=0.01,
        tokenizer_min_frequency=2,
        model_max_length=512,
    )


@pytest.fixture
def write_cfg(tmp_path: Path) -> Callable[[dict[str, Any]], Path]:
    """Write a config dict to a YAML file in tmp_path and return its path."""
    counter = {"n": 0}

    def _write(data: dict[str, Any], sort_keys: bool = False) -> Path:
        counter["n"] += 1
        path = tmp_path / f"cfg_{counter['n']}.yaml"
        path.write_text(yaml.safe_dump(data, sort_keys=sort_keys), encoding="utf-8")
        return path

    return _write


@pytest.fixture
def tiny_data(tmp_path: Path) -> Path:
    """Synthetic uint16 shards (vocab 512) in the Phase 2 layout, for the training tests."""
    from fixtures.make_tiny_shards import make_tiny_shards

    out = tmp_path / "data"
    make_tiny_shards(out, vocab_size=512, n_train_docs=60, n_val_docs=20, seed=0)
    return out


@pytest.fixture(autouse=True)
def _wandb_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """W&B never starts in tests (it would try the network)."""
    monkeypatch.setenv("WANDB_MODE", "disabled")
