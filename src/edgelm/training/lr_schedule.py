"""Stateless LR schedule: linear warmup, then cosine decay to ``lr_min``.

There is no scheduler object: the optimizer step counter is the whole schedule state, so resume
needs nothing extra.
"""

from __future__ import annotations

import math

__all__ = ["lr_at"]


def lr_at(step: int, warmup_steps: int, total_steps: int, lr_peak: float, lr_min: float) -> float:
    """LR for optimizer step ``step`` (0-based).

    - ``step < warmup_steps``: ``lr_peak * (step + 1) / warmup_steps``, i.e. ``lr_peak /
      warmup_steps`` at step 0, rising linearly to ``lr_peak``.
    - ``warmup_steps <= step < total_steps``: cosine from ``lr_peak`` (at ``warmup_steps``) down
      towards ``lr_min`` (reached at ``total_steps``).
    - ``step >= total_steps``: ``lr_min``.
    """
    if step < 0 or warmup_steps < 0 or total_steps < 0:
        raise ValueError("step, warmup_steps and total_steps must be >= 0")
    if not 0.0 <= lr_min <= lr_peak:
        raise ValueError(f"need 0 <= lr_min <= lr_peak, got lr_min={lr_min}, lr_peak={lr_peak}")
    if step >= total_steps:
        return lr_min
    if step < warmup_steps:
        return lr_peak * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return lr_min + 0.5 * (lr_peak - lr_min) * (1.0 + math.cos(math.pi * progress))
