"""Shared Phase 4 test helpers: tiny configs, a fake Hub, and spawned gloo workers.

Worker functions live here (not in test modules) so ``torch.multiprocessing.spawn`` can import
them in the child processes. Children start fresh interpreters, so the conftest network guard
does not apply there; they only talk to each other over gloo on loopback.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from edgelm.utils.config import (
    DataConfig,
    ExperimentConfig,
    LogConfig,
    ModelConfig,
    TrainConfig,
)

TINY_MODEL = dict(
    vocab_size=512,
    d_model=64,
    n_layers=2,
    n_heads=4,
    n_kv_heads=2,
    ffn_dim=128,
    max_seq_len=64,
    rope_theta=10000.0,
    norm_eps=1e-5,
    tie_embeddings=True,
    init_std=0.02,
)

TINY_TRAIN = dict(
    seed=1234,
    micro_batch_size=2,
    grad_accum_steps=1,
    total_tokens=64 * 20,
    lr_peak=3e-3,
    lr_min=3e-4,
    warmup_steps=2,
    weight_decay=0.1,
    beta1=0.9,
    beta2=0.95,
    eps=1e-8,
    grad_clip=1.0,
    amp_dtype="fp32",
    compile=False,
    eval_every=1000,
    eval_batches=2,
    ckpt_every=1000,
    keep_local_ckpts=2,
    ckpt_dir="UNSET",
    hub_repo_id=None,
    max_session_hours=1.0,
)


def tiny_cfg_dict(data_dir: Path, ckpt_dir: Path, seq_len: int = 32, **train: Any) -> dict:
    t = dict(TINY_TRAIN, ckpt_dir=str(ckpt_dir))
    t.update(train)
    return {
        "model": dict(TINY_MODEL),
        "data": {"data_dir": str(data_dir), "seq_len": seq_len},
        "train": t,
        "log": {
            "wandb_project": "edgelm-test",
            "wandb_entity": None,
            "run_name": "test",
            "log_every": 1,
            "wandb_enabled": False,
        },
    }


def tiny_exp_cfg(data_dir: Path, ckpt_dir: Path, seq_len: int = 32, **train: Any):
    d = tiny_cfg_dict(data_dir, ckpt_dir, seq_len, **train)
    return ExperimentConfig(
        model=ModelConfig(**d["model"]),
        data=DataConfig(**d["data"]),
        train=TrainConfig(**d["train"]),
        log=LogConfig(**d["log"]),
    )


def param_checksum(model) -> str:
    h = hashlib.sha256()
    for name, p in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class FakeHub:
    """Stands in for HubSync on rank 0 and records how the trainer drives it."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.errors: list[str] = []

    def ensure_repo(self) -> None:
        self.calls.append(["ensure_repo"])

    def download_latest(self, dest) -> None:
        self.calls.append(["download_latest", str(dest)])
        return None

    def submit(self, path) -> None:
        self.calls.append(["submit", Path(path).name])

    @property
    def in_flight(self) -> set[str]:
        return set()

    def wait(self, timeout=None) -> bool:
        self.calls.append(["wait"])
        return True


def _init_worker(rank: int, world_size: int, init_file: str):
    import torch

    from edgelm.training.distributed import setup_distributed

    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world_size), LOCAL_RANK=str(rank))
    torch.set_num_threads(1)
    return setup_distributed(device="cpu", init_method=f"file://{init_file}")


def train_worker(
    rank: int,
    world_size: int,
    init_file: str,
    cfg: ExperimentConfig,
    out_dir: str,
    trainer_kwargs: dict,
    options: dict,
) -> None:
    """Run a Trainer on one rank; write ``out_dir/rank<r>.json`` with what the test needs.

    options: ``checksums`` (record a param checksum per step), ``stop_at`` (rank 0 requests a
    graceful stop after that step), ``fake_hub`` (rank 0 gets a FakeHub), ``deterministic``.
    """
    import torch

    from edgelm.training.distributed import cleanup
    from edgelm.training.trainer import Trainer

    dist = _init_worker(rank, world_size, init_file)
    try:
        if options.get("deterministic", True):
            torch.use_deterministic_algorithms(True)
        record: dict[str, Any] = {"checksums": []}
        hub = FakeHub() if options.get("fake_hub") and rank == 0 else None
        trainer: Trainer | None = None

        def callback(step: int, model) -> None:
            if options.get("checksums"):
                record["checksums"].append(param_checksum(model))
            if rank == 0 and options.get("stop_at") == step and trainer is not None:
                trainer.request_stop()

        trainer = Trainer(
            cfg,
            dist,
            use_wandb=False,
            verbose=False,
            hub=hub,
            step_callback=callback,
            **trainer_kwargs,
        )
        summary = trainer.train()
        record.update(
            summary=summary,
            losses=trainer.loss_history,
            data_state=trainer.stream.state_dict(),
            hub_calls=hub.calls if hub else None,
        )
        Path(out_dir, f"rank{rank}.json").write_text(json.dumps(record), encoding="utf-8")
    finally:
        cleanup()


def spawn_train(
    tmp_path: Path,
    tag: str,
    cfg: ExperimentConfig,
    world_size: int = 2,
    trainer_kwargs: dict | None = None,
    options: dict | None = None,
) -> list[dict]:
    """Run ``train_worker`` on ``world_size`` fresh processes (a NEW process group each call)."""
    import torch.multiprocessing as mp

    out_dir = tmp_path / f"out_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    init_file = tmp_path / f"pg_init_{tag}"
    if init_file.exists():
        init_file.unlink()
    mp.spawn(
        train_worker,
        args=(world_size, str(init_file), cfg, str(out_dir), trainer_kwargs or {}, options or {}),
        nprocs=world_size,
        join=True,
    )
    return [
        json.loads((out_dir / f"rank{r}.json").read_text(encoding="utf-8"))
        for r in range(world_size)
    ]
