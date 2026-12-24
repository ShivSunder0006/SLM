"""Shared fixtures. Tests must never touch the network."""

from __future__ import annotations

import socket
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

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
def write_cfg(tmp_path: Path) -> Callable[[dict[str, Any]], Path]:
    """Write a config dict to a YAML file in tmp_path and return its path."""
    counter = {"n": 0}

    def _write(data: dict[str, Any], sort_keys: bool = False) -> Path:
        counter["n"] += 1
        path = tmp_path / f"cfg_{counter['n']}.yaml"
        path.write_text(yaml.safe_dump(data, sort_keys=sort_keys), encoding="utf-8")
        return path

    return _write
