"""P4-AC9: CPU overfit-one-batch reaches loss < 0.05 within 300 steps."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from train_helpers import tiny_exp_cfg  # noqa: E402

from edgelm.training.distributed import DistInfo  # noqa: E402
from edgelm.training.trainer import Trainer  # noqa: E402

DIST = DistInfo(rank=0, local_rank=0, world_size=1, device=torch.device("cpu"), is_main=True)


def test_overfit_one_batch(tiny_data, tmp_path):
    steps = 300
    cfg = tiny_exp_cfg(
        tiny_data,
        tmp_path / "ckpt",
        total_tokens=4 * 32 * steps,
        micro_batch_size=4,
        lr_peak=1e-2,
        lr_min=1e-3,
        warmup_steps=10,
        weight_decay=0.0,
    )
    trainer = Trainer(
        cfg, DIST, resume="none", overfit_one_batch=True, use_wandb=False, verbose=False
    )
    summary = trainer.train()
    losses = trainer.loss_history
    assert summary["step"] == steps and len(losses) == steps
    first_ok = next((i for i, v in enumerate(losses) if v < 0.05), None)
    assert first_ok is not None, f"min loss {min(losses):.4f} after {steps} steps"
    assert losses[0] > 5.0  # started near ln(512) = 6.24
    assert summary["last_ckpt"] is None  # no checkpoints in overfit mode
