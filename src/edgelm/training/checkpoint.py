"""Atomic training checkpoints.

Layout of ``<root>/step_<N>/`` (written as ``step_<N>.tmp/`` and renamed when complete):

- ``model.safetensors``: FP32 weights (tied ``lm_head`` dropped, see ``weights_io``)
- ``train_state.pt``: optimizer, GradScaler, ``TrainState`` and the data-stream state
- ``rng_rank<r>.pt``: Python, NumPy, torch CPU and CUDA RNG state of rank ``r``
- ``config.yaml``: the resolved experiment config
- ``meta.json``: step, tokens seen, config hash, git commit, data ``meta.json`` SHA-256, world
  size, val loss, time
- ``metrics.jsonl``: a copy of the run's metrics up to this step (so a Hub copy carries them)
- ``COMPLETE``: written last, with the SHA-256 of every other file

A directory counts as a checkpoint only if its name is ``step_<N>`` and it holds ``COMPLETE``,
so a crash at any point leaves the previous checkpoint as the latest.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import time
import warnings
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import nn

from edgelm.model.weights_io import load_weights, save_weights
from edgelm.training.distributed import DistInfo, barrier, broadcast_flag
from edgelm.utils.config import ExperimentConfig, config_hash, to_dict

__all__ = [
    "TrainState",
    "ConfigMismatchError",
    "save_checkpoint",
    "load_checkpoint",
    "find_latest_complete",
    "list_complete",
    "is_complete",
    "step_of",
    "ckpt_name",
    "read_ckpt_meta",
    "prune_checkpoints",
    "unwrap_model",
    "file_sha256",
    "git_commit",
    "COMPLETE",
    "MODEL_FILE",
    "STATE_FILE",
    "CONFIG_FILE",
    "META_FILE",
    "METRICS_FILE",
]

COMPLETE = "COMPLETE"
MODEL_FILE = "model.safetensors"
STATE_FILE = "train_state.pt"
CONFIG_FILE = "config.yaml"
META_FILE = "meta.json"
METRICS_FILE = "metrics.jsonl"
FORMAT_VERSION = 1
_CKPT_RE = re.compile(r"^step_(\d+)$")


@dataclass
class TrainState:
    step: int = 0
    tokens_seen: int = 0
    best_val: float | None = None
    wandb_run_id: str | None = None
    skipped_steps: int = 0
    best_ckpt: str | None = None  # name of the step dir that held the best val loss


class ConfigMismatchError(ValueError):
    """Resuming with a different config hash, world size or dataset."""


# --------------------------------------------------------------------------- helpers


def ckpt_name(step: int) -> str:
    return f"step_{int(step)}"


def step_of(path: Path) -> int | None:
    m = _CKPT_RE.match(Path(path).name)
    return int(m.group(1)) if m else None


def is_complete(path: Path) -> bool:
    path = Path(path)
    return step_of(path) is not None and (path / COMPLETE).is_file()


def list_complete(root: Path) -> list[Path]:
    """Complete checkpoints under ``root``, oldest step first."""
    root = Path(root)
    if not root.is_dir():
        return []
    found = [p for p in root.iterdir() if p.is_dir() and is_complete(p)]
    return sorted(found, key=lambda p: step_of(p) or 0)


def find_latest_complete(root: Path) -> Path | None:
    done = list_complete(root)
    return done[-1] if done else None


def read_ckpt_meta(path: Path) -> dict[str, Any]:
    return json.loads((Path(path) / META_FILE).read_text(encoding="utf-8"))


def unwrap_model(model: nn.Module) -> nn.Module:
    """Strip DDP (``.module``) and torch.compile (``._orig_mod``) wrappers."""
    while True:
        if hasattr(model, "_orig_mod"):
            model = model._orig_mod  # type: ignore[assignment]
        elif isinstance(model, nn.parallel.DistributedDataParallel):
            model = model.module
        else:
            return model


def file_sha256(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def git_commit() -> str | None:
    """HEAD of the repo this package lives in, or None (no git / not a checkout)."""
    for cwd in (Path(__file__).resolve().parents[3], Path.cwd()):
        try:
            out = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        sha = out.stdout.strip()
        if re.fullmatch(r"[0-9a-f]{40}", sha):
            return sha
    return None


def _rng_state(dist: DistInfo) -> dict[str, Any]:
    name, keys, pos, has_gauss, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": {
            "name": name,
            "keys": keys.tolist(),
            "pos": int(pos),
            "has_gauss": int(has_gauss),
            "cached_gaussian": float(cached),
        },
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(dist.device) if dist.device.type == "cuda" else None,
    }


def _set_rng_state(state: dict[str, Any], dist: DistInfo) -> None:
    py = state["python"]
    random.setstate((py[0], tuple(py[1]), py[2]))
    n = state["numpy"]
    np.random.set_state(
        (
            n["name"],
            np.asarray(n["keys"], dtype=np.uint32),
            n["pos"],
            n["has_gauss"],
            n["cached_gaussian"],
        )
    )
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and dist.device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], dist.device)


def _write_complete(path: Path, step: int) -> None:
    """Write the ``COMPLETE`` marker (file hashes) atomically; separate so tests can fail it."""
    files = {
        p.name: file_sha256(p)
        for p in sorted(Path(path).iterdir())
        if p.is_file() and p.name != COMPLETE
    }
    tmp = Path(path) / (COMPLETE + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"step": int(step), "files": files}, f, indent=2, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, Path(path) / COMPLETE)


def prune_checkpoints(root: Path, keep: int, protect: Iterable[str] = ()) -> list[Path]:
    """Delete all but the newest ``keep`` complete checkpoints (and any in ``protect``), plus
    every incomplete ``step_*`` / ``step_*.tmp`` leftover. Returns what was removed."""
    root = Path(root)
    keep = max(1, int(keep))
    protect = {p for p in protect if p}
    complete = list_complete(root)
    keep_names = {p.name for p in complete[-keep:]} | protect
    removed = []
    for p in sorted(root.iterdir()) if root.is_dir() else []:
        if not p.is_dir():
            continue
        stale_tmp = p.name.endswith(".tmp") and step_of(Path(p.name[: -len(".tmp")])) is not None
        is_step = step_of(p) is not None
        if stale_tmp or (is_step and p.name not in keep_names):
            shutil.rmtree(p, ignore_errors=True)
            removed.append(p)
    return removed


# --------------------------------------------------------------------------- save / load


def save_checkpoint(
    root: Path,
    step: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    state: TrainState,
    data_state: dict,
    cfg: ExperimentConfig,
    dist: DistInfo,
    *,
    data_meta_sha256: str | None = None,
    val_loss: float | None = None,
    is_best: bool = False,
    keep: int | None = None,
    protect: Iterable[str] = (),
) -> Path:
    """Write ``root/step_<step>`` atomically. Collective: every rank must call it.

    Every rank writes its own RNG file; rank 0 writes everything else into ``step_<N>.tmp``,
    renames it after a barrier, writes ``COMPLETE`` last and prunes old checkpoints. If a
    complete ``step_<N>`` already exists (e.g. a stop right after a resume) it is kept as is.
    """
    root = Path(root)
    final = root / ckpt_name(step)
    tmp = root / (final.name + ".tmp")
    if broadcast_flag(dist.is_main and is_complete(final), dist):
        barrier(dist)
        return final

    if dist.is_main:
        root.mkdir(parents=True, exist_ok=True)
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir()
    barrier(dist)

    torch.save(_rng_state(dist), tmp / f"rng_rank{dist.rank}.pt")
    if dist.is_main:
        save_weights(unwrap_model(model), tmp / MODEL_FILE)  # type: ignore[arg-type]
        torch.save(
            {
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "train_state": dataclasses.asdict(state),
                "data_state": {k: int(v) for k, v in data_state.items()},
            },
            tmp / STATE_FILE,
        )
        (tmp / CONFIG_FILE).write_text(
            yaml.safe_dump(to_dict(cfg), sort_keys=False), encoding="utf-8"
        )
        meta = {
            "format_version": FORMAT_VERSION,
            "step": int(step),
            "tokens_seen": int(state.tokens_seen),
            "config_hash": config_hash(cfg),
            "git_commit": git_commit(),
            "data_meta_sha256": data_meta_sha256,
            "world_size": dist.world_size,
            "val_loss": val_loss,
            "is_best": bool(is_best),
            "data_state": {k: int(v) for k, v in data_state.items()},
            "wandb_run_id": state.wandb_run_id,
            "torch_version": torch.__version__,
            "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        (tmp / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
        metrics = root / METRICS_FILE
        if metrics.is_file():
            shutil.copyfile(metrics, tmp / METRICS_FILE)
    barrier(dist)

    if dist.is_main:
        if final.exists():  # an incomplete leftover from a crash at the same step
            shutil.rmtree(final)
        os.replace(tmp, final)
        _write_complete(final, step)
        prune_checkpoints(
            root, cfg.train.keep_local_ckpts if keep is None else keep, protect=protect
        )
    barrier(dist)
    return final


def check_resume_compat(
    meta: dict[str, Any],
    cfg: ExperimentConfig | None,
    dist: DistInfo,
    data_meta_sha256: str | None = None,
    allow_config_change: bool = False,
) -> list[str]:
    """Differences between a checkpoint and this run. Raises unless ``allow_config_change``."""
    problems = []
    if cfg is not None and meta.get("config_hash") != config_hash(cfg):
        problems.append(f"config hash {meta.get('config_hash')} -> {config_hash(cfg)}")
    if meta.get("world_size") not in (None, dist.world_size):
        problems.append(f"world size {meta.get('world_size')} -> {dist.world_size}")
    saved_data = meta.get("data_meta_sha256")
    if saved_data and data_meta_sha256 and saved_data != data_meta_sha256:
        problems.append(f"data meta sha256 {saved_data} -> {data_meta_sha256}")
    if problems and not allow_config_change:
        raise ConfigMismatchError(
            "checkpoint does not match this run: "
            + "; ".join(problems)
            + " (pass --allow-config-change to resume anyway)"
        )
    return problems


def load_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    scaler: torch.amp.GradScaler | None,
    dist: DistInfo,
    *,
    cfg: ExperimentConfig | None = None,
    allow_config_change: bool = False,
    data_meta_sha256: str | None = None,
) -> tuple[TrainState, dict]:
    """Restore weights, optimizer, scaler and this rank's RNG; return (TrainState, data state).

    With ``cfg`` the stored config hash, world size and data hash must match unless
    ``allow_config_change`` (then the differences only warn).
    """
    path = Path(path)
    if not is_complete(path):
        raise FileNotFoundError(f"{path} is not a complete checkpoint (no {COMPLETE})")
    problems = check_resume_compat(
        read_ckpt_meta(path), cfg, dist, data_meta_sha256, allow_config_change
    )
    for p in problems:
        warnings.warn(f"resuming despite changed {p}", stacklevel=2)

    load_weights(unwrap_model(model), path / MODEL_FILE, strict=True)  # type: ignore[arg-type]
    blob = torch.load(path / STATE_FILE, map_location="cpu", weights_only=True)
    if optimizer is not None:
        optimizer.load_state_dict(blob["optimizer"])
    if scaler is not None and scaler.is_enabled():
        if blob["scaler"]:
            scaler.load_state_dict(blob["scaler"])
        else:
            warnings.warn(
                "checkpoint has no GradScaler state; starting a fresh scale", stacklevel=2
            )

    rng_file = path / f"rng_rank{dist.rank}.pt"
    if rng_file.is_file():
        _set_rng_state(torch.load(rng_file, map_location="cpu", weights_only=True), dist)
    else:
        warnings.warn(f"{rng_file.name} missing; RNG state not restored", stacklevel=2)
    return TrainState(**blob["train_state"]), dict(blob["data_state"])
