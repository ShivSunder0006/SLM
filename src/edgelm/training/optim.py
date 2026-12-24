"""AdamW with two parameter groups (decay on matrices, none on norms)."""

from __future__ import annotations

import inspect
import warnings

import torch
from torch import nn

from edgelm.utils.config import TrainConfig

__all__ = ["build_optimizer", "param_groups"]


def param_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    """``ndim >= 2`` (all Linear weights and the tied embedding) decay; ``ndim < 2`` don't.

    ``named_parameters`` dedupes shared tensors, so a tied embedding appears once.
    """
    decay, no_decay = [], []
    for _, p in model.named_parameters():
        if p.requires_grad:
            (decay if p.ndim >= 2 else no_decay).append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def build_optimizer(model: nn.Module, cfg: TrainConfig, device: torch.device) -> torch.optim.AdamW:
    """AdamW; ``fused=True`` on CUDA when supported, else the foreach implementation."""
    groups = param_groups(model, cfg.weight_decay)
    kwargs = dict(lr=cfg.lr_peak, betas=(cfg.beta1, cfg.beta2), eps=cfg.eps)
    if device.type == "cuda" and "fused" in inspect.signature(torch.optim.AdamW).parameters:
        try:
            return torch.optim.AdamW(groups, fused=True, **kwargs)
        except (RuntimeError, TypeError, ValueError) as exc:  # pragma: no cover - GPU only
            warnings.warn(f"fused AdamW unavailable ({exc}); using foreach", stacklevel=2)
            return torch.optim.AdamW(groups, foreach=True, **kwargs)
    return torch.optim.AdamW(groups, **kwargs)
