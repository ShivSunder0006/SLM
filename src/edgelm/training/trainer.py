"""DDP training loop: FP16 autocast + GradScaler, grad accumulation, cosine LR, clipping,
eval, atomic Hub-synced checkpoints, exact resume and a graceful, rank-agreed stop.

One optimizer step = ``grad_accum_steps`` micro-steps on every rank, so
``tokens_per_step = micro_batch_size * grad_accum_steps * world_size * seq_len`` and
``total_steps = total_tokens // tokens_per_step``.

Order inside a step: (rank-0 stop decision, broadcast) -> set LR from ``lr_at(step)`` ->
micro-steps (``no_sync`` on all but the last; ``scaler.scale(loss / accum).backward()``) ->
``unscale_`` -> ``clip_grad_norm_`` (pre-clip norm logged) -> ``scaler.step`` ->
``scaler.update`` (a decreased scale means the step was skipped) -> step += 1 -> log / eval /
checkpoint on fixed step multiples, so every rank runs the same collectives.
"""

from __future__ import annotations

import contextlib
import inspect
import math
import os
import shutil
import signal
import threading
import time
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from edgelm.data.loader import PackedDataStream, fixed_eval_batches
from edgelm.data.shards import open_shard
from edgelm.model.param_count import count_unique_parameters
from edgelm.model.transformer import EdgeLMForCausalLM
from edgelm.training.checkpoint import (
    METRICS_FILE,
    TrainState,
    check_resume_compat,
    ckpt_name,
    file_sha256,
    find_latest_complete,
    is_complete,
    load_checkpoint,
    read_ckpt_meta,
    save_checkpoint,
)
from edgelm.training.distributed import (
    DistInfo,
    all_reduce_mean,
    broadcast_int,
    broadcast_object,
)
from edgelm.training.loggers import MetricLogger, truncate_metrics
from edgelm.training.lr_schedule import lr_at
from edgelm.training.optim import build_optimizer
from edgelm.utils.config import ExperimentConfig, config_hash, to_dict
from edgelm.utils.seed import seed_everything

__all__ = [
    "Trainer",
    "run_micro_steps",
    "flops_per_token",
    "REQUIRED_TRAIN_METRICS",
    "STOP_REASONS",
    "T4_FP16_PEAK_FLOPS",
]

# T4 dense FP16 tensor-core peak (NVIDIA datasheet), used only as the MFU denominator.
T4_FP16_PEAK_FLOPS = 65e12

REQUIRED_TRAIN_METRICS = (
    "loss",
    "lr",
    "grad_norm",
    "loss_scale",
    "skipped_steps",
    "tokens_seen",
    "tok_per_s",
    "step_time_s",
    "mfu",
    "max_mem_gb",
    "epoch",
)

_STOP_NONE, _STOP_DONE, _STOP_TIME, _STOP_SIGNAL, _STOP_REQUESTED, _STOP_ERROR = range(6)
STOP_REASONS = {
    _STOP_DONE: "done",
    _STOP_TIME: "max_session_hours",
    _STOP_SIGNAL: "signal",
    _STOP_REQUESTED: "stop_after_steps",
}


def _no_forward_buffer_sync() -> dict[str, bool]:
    """DDP kwargs that stop the per-forward buffer broadcast (the RoPE tables are identical
    constants on every rank). torch >= 2.16 renamed ``broadcast_buffers`` to
    ``forward_sync_buffers``; Kaggle's torch is older, so detect which one exists."""
    params = inspect.signature(DistributedDataParallel.__init__).parameters
    if "forward_sync_buffers" in params:
        return {"forward_sync_buffers": False}
    return {"broadcast_buffers": False}


def flops_per_token(n_params: int, n_layers: int, d_model: int, seq_len: int) -> int:
    """Training FLOPs per token: ``6N`` for the matmuls plus ``12 L d T`` for attention."""
    return 6 * n_params + 12 * n_layers * d_model * seq_len


def run_micro_steps(
    model: nn.Module,
    batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
    scaler: torch.amp.GradScaler,
    device: torch.device,
    amp_enabled: bool,
    ddp: DistributedDataParallel | None = None,
) -> torch.Tensor:
    """Forward/backward over ``batches`` (one per micro-step), accumulating ``loss / accum``.

    Gradients are all-reduced only on the last micro-step (``ddp.no_sync()`` before it).
    Returns the mean micro-batch loss (detached, FP32).
    """
    accum = len(batches)
    total = torch.zeros((), dtype=torch.float32, device=device)
    for i, (x, y) in enumerate(batches):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        sync = ddp.no_sync() if ddp is not None and i < accum - 1 else contextlib.nullcontext()
        with sync:
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                _, loss = model(x, y)
            scaler.scale(loss / accum).backward()
        total += loss.detach().float()
    return total / accum


class Trainer:
    def __init__(
        self,
        cfg: ExperimentConfig,
        dist: DistInfo,
        resume: str = "auto",
        allow_config_change: bool = False,
        overfit_one_batch: bool = False,
        *,
        use_wandb: bool = True,
        stop_after_steps: int | None = None,
        hub: Any = None,
        step_callback: Callable[[int, nn.Module], None] | None = None,
        verbose: bool = True,
    ) -> None:
        self.cfg = cfg
        self.dist = dist
        self.device = dist.device
        self.overfit_one_batch = overfit_one_batch
        self.stop_after_steps = stop_after_steps
        self.step_callback = step_callback
        self.verbose = verbose and dist.is_main
        self.loss_history: list[float] = []
        self._signal_flag = False
        self._session_start = time.time()
        t = cfg.train

        self.ckpt_dir = Path(t.ckpt_dir)
        self.data_dir = Path(cfg.data.data_dir)
        self.seq_len = cfg.data.seq_len
        self.accum = t.grad_accum_steps
        self.tokens_per_step = (
            t.micro_batch_size * t.grad_accum_steps * dist.world_size * self.seq_len
        )
        self.total_steps = t.total_tokens // self.tokens_per_step
        if self.total_steps < 1:
            raise ValueError(
                f"train.total_tokens={t.total_tokens} is less than one step "
                f"({self.tokens_per_step} tokens)"
            )
        if not overfit_one_batch and t.warmup_steps >= self.total_steps:
            raise ValueError(
                f"train.warmup_steps={t.warmup_steps} >= total_steps={self.total_steps}"
            )
        if stop_after_steps is not None and stop_after_steps < 1:
            raise ValueError("stop_after_steps must be >= 1")

        self.amp_enabled = t.amp_dtype == "fp16" and self.device.type == "cuda"
        if t.amp_dtype == "fp16" and not self.amp_enabled:
            warnings.warn("amp_dtype=fp16 needs CUDA; running FP32 on CPU", stacklevel=2)

        # Identical init on every rank (DDP also broadcasts rank 0's weights), then per-rank RNG.
        torch.manual_seed(t.seed)
        self.model = EdgeLMForCausalLM(cfg.model).to(self.device)
        seed_everything(t.seed, dist.rank)
        self.n_params = count_unique_parameters(self.model)
        self.flops_per_token = flops_per_token(
            self.n_params, cfg.model.n_layers, cfg.model.d_model, self.seq_len
        )
        self.optimizer = build_optimizer(self.model, t, self.device)
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=self.amp_enabled)

        meta_path = self.data_dir / cfg.data.meta_file
        self.data_meta_sha256 = file_sha256(meta_path) if meta_path.is_file() else None
        self.stream = PackedDataStream(
            open_shard(self.data_dir / cfg.data.train_file),
            self.seq_len,
            t.micro_batch_size,
            dist.rank,
            dist.world_size,
            t.seed,
        )
        self.eval_batches: list = []
        if not overfit_one_batch and t.eval_batches > 0:
            self.eval_batches = fixed_eval_batches(
                open_shard(self.data_dir / cfg.data.val_file),
                self.seq_len,
                t.micro_batch_size,
                t.eval_batches,
                dist.rank,
                dist.world_size,
            )

        self.hub = hub
        if self.hub is None and t.hub_repo_id and dist.is_main:
            from edgelm.training.hub_sync import HubSync

            self.hub = HubSync(t.hub_repo_id, token=os.environ.get("HF_TOKEN"), keep=2)

        self.state = TrainState()
        self.resumed_from: Path | None = None
        self.config_changes: list[str] = []
        self._resume(resume, allow_config_change)
        if self.hub is not None and dist.is_main:
            self.hub.ensure_repo()  # fail fast on a bad token, before any GPU time is spent

        self.logger = MetricLogger(
            self.ckpt_dir / METRICS_FILE,
            cfg.log,
            dist.is_main,
            resume_id=self.state.wandb_run_id,
            use_wandb=use_wandb,
            run_config=to_dict(cfg),
            wandb_dir=self.ckpt_dir,
        )
        if dist.is_main:
            self.state.wandb_run_id = self.logger.run_id

        self._ddp: DistributedDataParallel | None = None
        self.train_model: nn.Module = self.model
        if dist.is_distributed:
            self._ddp = DistributedDataParallel(
                self.model,
                device_ids=[dist.local_rank] if self.device.type == "cuda" else None,
                **_no_forward_buffer_sync(),
            )
            self.train_model = self._ddp
        if t.compile:
            self.train_model = torch.compile(self.train_model)  # type: ignore[assignment]

    # ------------------------------------------------------------------ setup helpers

    def _print(self, msg: str) -> None:
        if self.verbose:
            print(msg, flush=True)

    def _resume(self, mode: str, allow_config_change: bool) -> None:
        """Pick the checkpoint on rank 0 (local -> Hub -> fresh), broadcast it, load everywhere."""
        decision: tuple[str, str | None]
        error: Exception | None = None
        if self.dist.is_main:
            try:
                path: Path | None = None
                if mode == "auto":
                    path = find_latest_complete(self.ckpt_dir)
                    if path is None and self.hub is not None:
                        path = self.hub.download_latest(self.ckpt_dir)
                elif mode == "none":
                    existing = find_latest_complete(self.ckpt_dir)
                    if existing is not None:
                        raise FileExistsError(
                            f"--resume none, but {self.ckpt_dir} already holds {existing.name}; "
                            "use a fresh --ckpt-dir or --resume auto"
                        )
                else:
                    path = Path(mode)
                    if not is_complete(path):
                        raise FileNotFoundError(f"--resume {mode}: not a complete checkpoint")
                if path is not None:
                    meta = read_ckpt_meta(path)
                    check_resume_compat(
                        meta, self.cfg, self.dist, self.data_meta_sha256, allow_config_change
                    )
                decision = ("ok", str(path) if path is not None else None)
            except Exception as exc:  # tell the other ranks instead of leaving them blocked
                error = exc
                decision = ("error", f"{type(exc).__name__}: {exc}")
        else:
            decision = ("ok", None)
        decision = broadcast_object(decision, self.dist)
        if decision[0] == "error":
            if error is not None:
                raise error
            raise RuntimeError(f"resume failed on rank 0: {decision[1]}")
        if decision[1] is None:  # fresh start: drop metrics of any earlier, checkpoint-less run
            if self.dist.is_main:
                truncate_metrics(self.ckpt_dir / METRICS_FILE, 0)
            return

        path = Path(decision[1])
        self.config_changes = check_resume_compat(
            read_ckpt_meta(path), self.cfg, self.dist, self.data_meta_sha256, True
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # differences are logged as an event instead
            self.state, data_state = load_checkpoint(
                path,
                self.model,
                self.optimizer,
                self.scaler,
                self.dist,
                cfg=self.cfg,
                allow_config_change=allow_config_change,
                data_meta_sha256=self.data_meta_sha256,
            )
        self.stream.load_state_dict(data_state)
        self.resumed_from = path
        if self.dist.is_main:
            metrics = self.ckpt_dir / METRICS_FILE
            if not metrics.is_file() and (path / METRICS_FILE).is_file():
                shutil.copyfile(path / METRICS_FILE, metrics)  # e.g. resumed from the Hub
            truncate_metrics(metrics, self.state.step)

    def _install_signal_handlers(self) -> dict:
        previous: dict = {}
        if threading.current_thread() is not threading.main_thread():
            return previous

        def handler(signum, frame):
            self._signal_flag = True

        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                previous[sig] = signal.signal(sig, handler)
            except (ValueError, OSError):  # pragma: no cover - platform specific
                pass
        return previous

    # ------------------------------------------------------------------ loop pieces

    def request_stop(self) -> None:
        """Ask for a graceful stop at the next step boundary (same effect as SIGTERM)."""
        self._signal_flag = True

    def _stop_code(self, steps_this_session: int) -> int:
        if self.state.step >= self.total_steps:
            return _STOP_DONE
        if self._signal_flag:
            return _STOP_SIGNAL
        if self.stop_after_steps is not None and steps_this_session >= self.stop_after_steps:
            return _STOP_REQUESTED
        if time.time() - self._session_start >= self.cfg.train.max_session_hours * 3600:
            return _STOP_TIME
        return _STOP_NONE

    @torch.no_grad()
    def evaluate(self) -> float | None:
        """Mean val loss over the fixed eval chunks, averaged across ranks."""
        if not self.eval_batches:
            return None
        self.model.eval()
        total = 0.0
        for x, y in self.eval_batches:
            with torch.autocast(
                device_type=self.device.type, dtype=torch.float16, enabled=self.amp_enabled
            ):
                _, loss = self.model(x.to(self.device), y.to(self.device))
            total += float(loss.float().item())
        self.model.train()
        return all_reduce_mean(total / len(self.eval_batches), self.dist)

    def _max_mem_gb(self) -> float:
        if self.device.type == "cuda":
            return torch.cuda.max_memory_allocated(self.device) / 1e9
        return 0.0

    def _save(self, val_loss: float | None, val_step: int | None) -> Path:
        step = self.state.step
        if self.eval_batches and val_step != step:
            val_loss = self.evaluate()
            self.logger.log({"val_loss": val_loss}, step)
        is_best = val_loss is not None and (
            self.state.best_val is None or val_loss < self.state.best_val
        )
        if is_best:
            self.state.best_val = val_loss
            self.state.best_ckpt = ckpt_name(step)
        protect = {self.state.best_ckpt or ""}
        if self.hub is not None:
            protect |= self.hub.in_flight
        t_save = time.perf_counter()
        path = save_checkpoint(
            self.ckpt_dir,
            step,
            self.train_model,
            self.optimizer,
            self.scaler,
            self.state,
            self.stream.state_dict(),
            self.cfg,
            self.dist,
            data_meta_sha256=self.data_meta_sha256,
            val_loss=val_loss,
            is_best=is_best,
            protect=protect,
        )
        if self.hub is not None and self.dist.is_main:
            self.hub.submit(path)
        save_s = time.perf_counter() - t_save
        self.logger.log(
            {"event": "checkpoint", "ckpt": path.name, "is_best": is_best, "ckpt_save_s": save_s},
            step,
        )
        self.last_ckpt = path
        return path

    # ------------------------------------------------------------------ main loop

    def train(self) -> dict[str, Any]:
        cfg, t, dist = self.cfg, self.cfg.train, self.dist
        self.last_ckpt: Path | None = None
        self.logger.log(
            {
                "event": "start",
                "resumed_from": self.resumed_from.name if self.resumed_from else None,
                "config_hash": config_hash(cfg),
                "config_changes": self.config_changes,
                "world_size": dist.world_size,
                "total_steps": self.total_steps,
                "tokens_per_step": self.tokens_per_step,
                "n_params": self.n_params,
                "amp": "fp16" if self.amp_enabled else "fp32",
                "overfit_one_batch": self.overfit_one_batch,
                "wandb_run_id": self.state.wandb_run_id,
                "data_state": self.stream.state_dict(),
            },
            self.state.step,
        )
        self._print(
            f"[edgelm] config_hash={config_hash(cfg)[:12]} world={dist.world_size} "
            f"step={self.state.step}/{self.total_steps} tokens/step={self.tokens_per_step} "
            f"resume={'from ' + str(self.resumed_from) if self.resumed_from else 'fresh'}"
        )
        params = list(self.model.parameters())  # unique (tied weight once)
        max_norm = t.grad_clip if t.grad_clip > 0 else math.inf
        steps_this_session = 0
        window_steps, window_time = 0, 0.0
        val_loss, val_step = None, None
        overfit_batches = None
        stop_code = _STOP_NONE
        previous_handlers = self._install_signal_handlers()
        self.model.train()
        try:
            while True:
                code = self._stop_code(steps_this_session) if dist.is_main else _STOP_NONE
                stop_code = broadcast_int(code, dist)
                if stop_code != _STOP_NONE:
                    break

                t0 = time.perf_counter()
                lr = lr_at(self.state.step, t.warmup_steps, self.total_steps, t.lr_peak, t.lr_min)
                for group in self.optimizer.param_groups:
                    group["lr"] = lr
                if self.overfit_one_batch:
                    if overfit_batches is None:
                        overfit_batches = [self.stream.next_batch() for _ in range(self.accum)]
                    batches = overfit_batches
                else:
                    batches = [self.stream.next_batch() for _ in range(self.accum)]
                loss = run_micro_steps(
                    self.train_model, batches, self.scaler, self.device, self.amp_enabled, self._ddp
                )
                scale_before = self.scaler.get_scale()
                self.scaler.unscale_(self.optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(params, max_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                skipped = self.scaler.is_enabled() and self.scaler.get_scale() < scale_before
                self.optimizer.zero_grad(set_to_none=True)
                loss_value = float(loss.item())  # syncs, so the step time below is real

                self.state.step += 1
                self.state.tokens_seen += self.tokens_per_step
                self.state.skipped_steps += int(skipped)
                steps_this_session += 1
                window_steps += 1
                window_time += time.perf_counter() - t0
                self.loss_history.append(loss_value)
                step = self.state.step
                if self.step_callback is not None:
                    self.step_callback(step, self.model)

                if step % cfg.log.log_every == 0 or step == self.total_steps:
                    tok_s = window_steps * self.tokens_per_step / max(window_time, 1e-9)
                    self.logger.log(
                        {
                            "loss": all_reduce_mean(loss_value, dist),
                            "lr": lr,
                            "grad_norm": float(grad_norm.item()),
                            "loss_scale": float(self.scaler.get_scale()),
                            "skipped_steps": self.state.skipped_steps,
                            "tokens_seen": self.state.tokens_seen,
                            "tok_per_s": tok_s,
                            "step_time_s": window_time / window_steps,
                            "mfu": tok_s
                            * self.flops_per_token
                            / (dist.world_size * T4_FP16_PEAK_FLOPS),
                            "max_mem_gb": self._max_mem_gb(),
                            "epoch": self.stream.epoch_float,
                        },
                        step,
                    )
                    window_steps, window_time = 0, 0.0

                if self.overfit_one_batch:
                    continue
                if self.eval_batches and step % t.eval_every == 0:
                    val_loss, val_step = self.evaluate(), step
                    self.logger.log({"val_loss": val_loss}, step)
                if step % t.ckpt_every == 0 and step < self.total_steps:
                    self._save(val_loss, val_step)

            if not self.overfit_one_batch and steps_this_session > 0:
                self._save(val_loss, val_step)
            if self.hub is not None and dist.is_main:
                t_wait = time.perf_counter()
                self.hub.wait()
                self.logger.log(
                    {
                        "event": "hub",
                        "upload_seconds": dict(getattr(self.hub, "upload_seconds", {})),
                        "final_wait_s": time.perf_counter() - t_wait,
                        "n_errors": len(getattr(self.hub, "errors", []) or []),
                    },
                    self.state.step,
                )
            reason = STOP_REASONS[stop_code]
            self.logger.log({"event": "stop", "reason": reason}, self.state.step)
            self._print(f"[edgelm] stopped ({reason}) at step {self.state.step}/{self.total_steps}")
        finally:
            for sig, h in previous_handlers.items():
                signal.signal(sig, h)
            self.logger.finish()

        return {
            "stop_reason": STOP_REASONS[stop_code],
            "step": self.state.step,
            "total_steps": self.total_steps,
            "tokens_seen": self.state.tokens_seen,
            "steps_this_session": steps_this_session,
            "skipped_steps": self.state.skipped_steps,
            "best_val": self.state.best_val,
            "last_ckpt": str(self.last_ckpt) if self.last_ckpt else None,
            "resumed_from": str(self.resumed_from) if self.resumed_from else None,
            "hub_errors": list(getattr(self.hub, "errors", []) or []),
        }
