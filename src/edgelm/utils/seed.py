"""Process-wide seeding."""

from __future__ import annotations

import random

import numpy as np


def seed_everything(seed: int, rank: int = 0) -> None:
    """Seed python, numpy and torch (and CUDA if available) with ``seed + rank``.

    torch is imported lazily so that importing ``edgelm`` never requires torch.
    """
    effective = seed + rank
    random.seed(effective)
    np.random.seed(effective)

    import torch

    torch.manual_seed(effective)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(effective)
