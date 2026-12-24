"""torchrun-aware process-group setup and the few collectives the trainer needs.

Every control-flow decision that differs between ranks (stop, resume path, checkpoint skip) is
made on rank 0 and broadcast, so ranks can never disagree about the step count; a disagreement
would deadlock NCCL.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as torch_dist

__all__ = [
    "DistInfo",
    "setup_distributed",
    "cleanup",
    "barrier",
    "broadcast_flag",
    "broadcast_int",
    "broadcast_object",
    "all_reduce_mean",
]

_TORCHRUN_VARS = ("RANK", "WORLD_SIZE", "LOCAL_RANK")


@dataclass(frozen=True)
class DistInfo:
    rank: int
    local_rank: int
    world_size: int
    device: torch.device
    is_main: bool

    @property
    def is_distributed(self) -> bool:
        return self.world_size > 1


def setup_distributed(device: str | None = None, init_method: str | None = None) -> DistInfo:
    """Initialise from torchrun env vars (NCCL on CUDA, gloo on CPU); single process otherwise.

    ``device`` forces "cpu" or "cuda" (tests force "cpu"). ``init_method`` defaults to
    ``env://``, which reads MASTER_ADDR/MASTER_PORT as set by torchrun.
    """
    use_cuda = torch.cuda.is_available() if device is None else device == "cuda"
    if use_cuda and not torch.cuda.is_available():
        raise RuntimeError("device='cuda' requested but CUDA is not available")

    if not all(v in os.environ for v in _TORCHRUN_VARS):
        dev = torch.device("cuda", 0) if use_cuda else torch.device("cpu")
        if use_cuda:
            torch.cuda.set_device(dev)
        return DistInfo(rank=0, local_rank=0, world_size=1, device=dev, is_main=True)

    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    if use_cuda:
        dev = torch.device("cuda", local_rank)
        torch.cuda.set_device(dev)
        backend = "nccl"
    else:
        dev = torch.device("cpu")
        backend = "gloo"
    if world_size > 1 and not torch_dist.is_initialized():
        torch_dist.init_process_group(
            backend=backend,
            init_method=init_method or "env://",
            rank=rank,
            world_size=world_size,
        )
    return DistInfo(
        rank=rank, local_rank=local_rank, world_size=world_size, device=dev, is_main=rank == 0
    )


def cleanup() -> None:
    if torch_dist.is_available() and torch_dist.is_initialized():
        torch_dist.destroy_process_group()


def _active(dist: DistInfo) -> bool:
    return dist.world_size > 1 and torch_dist.is_initialized()


def barrier(dist: DistInfo) -> None:
    if _active(dist):
        torch_dist.barrier()


def broadcast_int(value: int, dist: DistInfo) -> int:
    """Rank 0's ``value`` on every rank."""
    if not _active(dist):
        return int(value)
    t = torch.tensor([int(value)], dtype=torch.int64, device=dist.device)
    torch_dist.broadcast(t, src=0)
    return int(t.item())


def broadcast_flag(flag: bool, dist: DistInfo) -> bool:
    """Rank 0's ``flag`` on every rank."""
    return bool(broadcast_int(int(bool(flag)), dist))


def broadcast_object(obj: Any, dist: DistInfo) -> Any:
    """Rank 0's picklable ``obj`` on every rank."""
    if not _active(dist):
        return obj
    box = [obj if dist.is_main else None]
    torch_dist.broadcast_object_list(box, src=0, device=dist.device)
    return box[0]


def all_reduce_mean(x: float, dist: DistInfo) -> float:
    """Mean of ``x`` over ranks (float64 on the wire)."""
    if not _active(dist):
        return float(x)
    t = torch.tensor([float(x)], dtype=torch.float64, device=dist.device)
    torch_dist.all_reduce(t, op=torch_dist.ReduceOp.SUM)
    return float(t.item()) / dist.world_size
