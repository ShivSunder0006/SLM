"""Metric logging: ``metrics.jsonl`` (the source of truth, works offline) mirrored to W&B.

Only rank 0 logs; on other ranks every method is a no-op. W&B is optional: it is skipped when
``log.wandb_enabled`` is false, ``use_wandb=False`` (``--no-wandb``), ``WANDB_MODE=disabled``,
or ``wandb`` is not importable. Without ``WANDB_API_KEY`` (and no ``WANDB_MODE`` set) W&B runs
offline instead of prompting, so a missing secret can never hang a Kaggle job.
"""

from __future__ import annotations

import json
import logging
import math
import os
import secrets
import string
import time
from pathlib import Path
from typing import Any

from edgelm.utils.config import LogConfig

__all__ = ["MetricLogger", "new_run_id", "truncate_metrics"]

log = logging.getLogger("edgelm.log")


def new_run_id() -> str:
    """An 8-character W&B-compatible run id ([a-z0-9])."""
    alphabet = string.ascii_lowercase + string.digits
    return "".join(secrets.choice(alphabet) for _ in range(8))


def _jsonable(v: Any) -> Any:
    if hasattr(v, "item"):  # numpy / torch scalars
        v = v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return str(v)  # JSON has no inf/nan; keep the information
    return v


def truncate_metrics(path: Path, max_step: int) -> int:
    """Drop records with ``step > max_step`` (steps re-run after a resume). Returns kept count."""
    path = Path(path)
    if not path.is_file():
        return 0
    kept = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue  # a torn last line from a killed process
        if int(rec.get("step", 0)) <= max_step:
            kept.append(line)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(f"{k}\n" for k in kept), encoding="utf-8")
    os.replace(tmp, path)
    return len(kept)


class MetricLogger:
    def __init__(
        self,
        jsonl_path: Path,
        wandb_cfg: LogConfig | None,
        is_main: bool,
        resume_id: str | None = None,
        *,
        use_wandb: bool = True,
        run_config: dict[str, Any] | None = None,
        wandb_dir: Path | None = None,
    ) -> None:
        self.is_main = is_main
        self.run_id: str | None = None
        self._file = None
        self._wandb_run = None
        if not is_main:
            return
        self.path = Path(jsonl_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.path, "a", encoding="utf-8")  # closed in finish()
        self.run_id = resume_id or new_run_id()

        wants = (
            use_wandb
            and wandb_cfg is not None
            and wandb_cfg.wandb_enabled
            and os.environ.get("WANDB_MODE", "").lower() != "disabled"
        )
        if not wants:
            return
        try:
            import wandb
        except ImportError:
            log.warning("wandb is not installed; logging to %s only", self.path)
            return
        mode = None
        if not os.environ.get("WANDB_API_KEY") and not os.environ.get("WANDB_MODE"):
            mode = "offline"
            log.warning("WANDB_API_KEY not set: W&B runs offline (sync later with `wandb sync`)")
        assert wandb_cfg is not None
        self._wandb_run = wandb.init(
            project=wandb_cfg.wandb_project,
            entity=wandb_cfg.wandb_entity,
            name=wandb_cfg.run_name,
            id=self.run_id,
            resume="allow",
            config=run_config,
            dir=str(wandb_dir) if wandb_dir else None,
            mode=mode,
        )

    def log(self, metrics: dict[str, Any], step: int) -> None:
        if not self.is_main or self._file is None:
            return
        rec = {"step": int(step), "time": round(time.time(), 3)}
        rec.update({k: _jsonable(v) for k, v in metrics.items()})
        self._file.write(json.dumps(rec, sort_keys=False) + "\n")
        self._file.flush()
        if self._wandb_run is not None:
            numeric = {k: v for k, v in metrics.items() if isinstance(_jsonable(v), (int, float))}
            if numeric:
                self._wandb_run.log(numeric, step=int(step))

    def finish(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
        if self._wandb_run is not None:
            self._wandb_run.finish()
            self._wandb_run = None
