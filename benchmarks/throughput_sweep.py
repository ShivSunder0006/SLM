"""Throughput / memory sweep of the real training step on Kaggle T4s (Phase 5).

Driver (plain python): runs every point of the grid, each in its own ``torchrun`` process, and
merges the results into ``--out`` by key after every point (so a dead session keeps what it had):

    python benchmarks/throughput_sweep.py --config configs/edgelm_100m.yaml \\
        --micro-bs 8,16,32,64 --compile off,on --world 1,2 \\
        --out benchmarks/results/throughput_t4x2.json

Worker (``--worker``, launched by the driver through torchrun): measures ONE point.

Why one process per point: a CUDA OOM on only one rank would leave the other blocked in an NCCL
all-reduce forever. With one process per point, torchrun tears the group down when a rank dies
and the driver records the point as ``oom`` (or ``error`` / ``timeout``) and carries on with
clean GPU memory, fresh peak-memory counters and a fresh compile cache.

A point is ``(world, micro_bs, compile)`` with ``grad_accum = tokens_per_step // (micro_bs *
seq_len * world)``, so every point trains the same tokens per optimizer step. The worker builds a
fresh model and optimizer, feeds synthetic random tokens (no data dependency) and runs the exact
trainer step: ``run_micro_steps`` (``no_sync`` + FP16 autocast + scaled backward) ->
``unscale_`` -> clip -> ``scaler.step`` -> ``update``, with ``torch.cuda.synchronize`` around
every timed step.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
FORMAT_VERSION = 1
T4_FP16_PEAK_FLOPS = 65e12  # per GPU, dense FP16 tensor cores (same constant as the trainer)
SDPA_BACKENDS = ("FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION", "MATH")


# --------------------------------------------------------------------------- pure helpers


def grad_accum_for(tokens_per_step: int, micro_bs: int, seq_len: int, world: int) -> int:
    """Micro-steps per optimizer step that keep ``tokens_per_step`` exact."""
    if min(tokens_per_step, micro_bs, seq_len, world) < 1:
        raise ValueError("tokens_per_step, micro_bs, seq_len and world must be >= 1")
    per_micro = micro_bs * seq_len * world
    if tokens_per_step % per_micro:
        raise ValueError(
            f"tokens_per_step={tokens_per_step} is not a multiple of micro_bs*seq_len*world="
            f"{per_micro}"
        )
    return tokens_per_step // per_micro


def flops_per_token(cfg) -> int:
    """``6 N + 12 L d T`` for an ExperimentConfig (N = unique params, T = data.seq_len)."""
    from edgelm.model.param_count import analytic_param_count

    m = cfg.model
    n = analytic_param_count(m)["total"]
    return 6 * n + 12 * m.n_layers * m.d_model * cfg.data.seq_len


def point_key(config_name: str, world: int, micro_bs: int, compile_on: bool) -> str:
    return (
        f"{config_name}|world={world}|micro_bs={micro_bs}|compile={'on' if compile_on else 'off'}"
    )


def merge_results(existing: dict | None, points: dict[str, dict], run_meta: dict) -> dict:
    """Merge ``points`` into ``existing`` by key (new values win); append ``run_meta``."""
    out = {"format_version": FORMAT_VERSION, "points": {}, "runs": []}
    if existing:
        if existing.get("format_version", FORMAT_VERSION) != FORMAT_VERSION:
            raise ValueError("incompatible results file format")
        out["points"].update(existing.get("points", {}))
        out["runs"].extend(existing.get("runs", []))
    out["points"].update(points)
    if run_meta and run_meta not in out["runs"]:
        out["runs"].append(run_meta)
    return out


def choose_config(
    results: dict,
    config_name: str,
    world: int = 2,
    max_reserved_gb: float = 13.5,
) -> str | None:
    """Fastest ``ok`` point for ``world`` whose peak reserved memory is within the cap."""
    best, best_tps = None, -1.0
    for key, p in results.get("points", {}).items():
        if not key.startswith(f"{config_name}|world={world}|") or p.get("status") != "ok":
            continue
        if p["max_mem_reserved_gb"] > max_reserved_gb or not p.get("loss_finite", False):
            continue
        if p["tok_per_s"] > best_tps:
            best, best_tps = key, p["tok_per_s"]
    return best


def classify_sdpa_kernels(kernel_names: list[str]) -> str:
    """Which SDPA backend ran, from CUDA kernel names seen by the profiler."""
    names = [n.lower() for n in kernel_names]
    if any("flash" in n for n in names):
        return "FLASH_ATTENTION"
    if any("fmha" in n or "efficient" in n or ("cutlass" in n and "attention" in n) for n in names):
        return "EFFICIENT_ATTENTION"
    if any("cudnn" in n and ("sdpa" in n or "attn" in n or "fprop" in n) for n in names):
        return "CUDNN_ATTENTION"
    if any("softmax" in n for n in names):
        return "MATH"
    return "unknown"


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolated percentile, ``q`` in [0, 100]."""
    if not values:
        raise ValueError("no values")
    s = sorted(values)
    pos = (len(s) - 1) * q / 100.0
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def failure_status(text: str) -> str:
    if "OutOfMemoryError" in text or "CUDA out of memory" in text:
        return "oom"
    return "error"


# --------------------------------------------------------------------------- worker (GPU)


def detect_sdpa_backend(n_heads: int, head_dim: int, seq_len: int, batch: int, device) -> dict:
    """Which SDPA backends accept our shapes (fwd + bwd, FP16), and which one runs by default."""
    import torch
    import torch.nn.functional as F

    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
    except ImportError:
        return {"available": "unknown", "selected": "unknown"}

    def qkv():
        return [
            torch.randn(
                batch,
                n_heads,
                seq_len,
                head_dim,
                device=device,
                dtype=torch.float16,
                requires_grad=True,
            )
            for _ in range(3)
        ]

    available = []
    for name in SDPA_BACKENDS:
        backend = getattr(SDPBackend, name, None)
        if backend is None:
            continue
        try:
            q, k, v = qkv()
            with sdpa_kernel([backend]):
                F.scaled_dot_product_attention(q, k, v, is_causal=True).sum().backward()
            available.append(name)
        except RuntimeError:
            pass
    selected = "unknown"
    try:
        from torch.profiler import ProfilerActivity, profile

        q, k, v = qkv()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            F.scaled_dot_product_attention(q, k, v, is_causal=True).sum().backward()
            torch.cuda.synchronize(device)
        selected = classify_sdpa_kernels([e.key for e in prof.key_averages()])
    except Exception as exc:  # profiler/CUPTI unavailable: keep "unknown"
        print(f"[sweep] SDPA profiling unavailable: {exc!r}", file=sys.stderr)
    torch.cuda.empty_cache()
    return {"available": available, "selected": selected}


def measure_point(
    cfg,
    dist,
    micro_bs: int,
    compile_on: bool,
    tokens_per_step: int,
    warmup_steps: int,
    timed_steps: int,
) -> dict[str, Any]:
    import torch
    import torch.distributed as tdist
    from torch.nn.parallel import DistributedDataParallel

    from edgelm.model.transformer import EdgeLMForCausalLM
    from edgelm.training.optim import build_optimizer
    from edgelm.training.trainer import _no_forward_buffer_sync, run_micro_steps

    dev, world, seq_len = dist.device, dist.world_size, cfg.data.seq_len
    accum = grad_accum_for(tokens_per_step, micro_bs, seq_len, world)
    m = cfg.model
    sdpa = (
        detect_sdpa_backend(m.n_heads, m.d_model // m.n_heads, seq_len, min(micro_bs, 4), dev)
        if dist.is_main
        else {}
    )

    torch.manual_seed(0)
    model = EdgeLMForCausalLM(m).to(dev)
    optimizer = build_optimizer(model, cfg.train, dev)
    amp = cfg.train.amp_dtype == "fp16" and dev.type == "cuda"
    scaler = torch.amp.GradScaler(dev.type, enabled=amp)
    ddp = None
    train_model = model
    if world > 1:
        ddp = DistributedDataParallel(
            model, device_ids=[dist.local_rank], **_no_forward_buffer_sync()
        )
        train_model = ddp
    if compile_on:
        train_model = torch.compile(train_model)

    gen = torch.Generator(device=dev).manual_seed(1000 + dist.rank)
    batches = []
    for _ in range(accum):
        ids = torch.randint(3, m.vocab_size, (micro_bs, seq_len + 1), device=dev, generator=gen)
        batches.append((ids[:, :-1], ids[:, 1:]))
    params = list(model.parameters())

    torch.cuda.reset_peak_memory_stats(dev)
    times, losses, skipped = [], [], 0
    for i in range(warmup_steps + timed_steps):
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        loss = run_micro_steps(train_model, batches, scaler, dev, amp, ddp)
        scale_before = scaler.get_scale()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, cfg.train.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize(dev)
        dt = time.perf_counter() - t0
        losses.append(float(loss.item()))
        if i >= warmup_steps:
            times.append(dt)
            skipped += int(scaler.is_enabled() and scaler.get_scale() < scale_before)

    mem = torch.tensor(
        [torch.cuda.max_memory_allocated(dev), torch.cuda.max_memory_reserved(dev)],
        dtype=torch.float64,
        device=dev,
    )
    step_time = torch.tensor([statistics.fmean(times)], dtype=torch.float64, device=dev)
    if world > 1:
        tdist.all_reduce(mem, op=tdist.ReduceOp.MAX)
        tdist.all_reduce(step_time, op=tdist.ReduceOp.MAX)  # the slowest rank sets the pace

    mean_step = float(step_time.item())
    tok_per_s = tokens_per_step / mean_step
    fpt = flops_per_token(cfg)
    props = torch.cuda.get_device_properties(dev)
    return {
        "status": "ok",
        "world": world,
        "micro_bs": micro_bs,
        "grad_accum": accum,
        "compile": compile_on,
        "tokens_per_step": tokens_per_step,
        "warmup_steps": warmup_steps,
        "timed_steps": timed_steps,
        "tok_per_s": tok_per_s,
        "step_time_s": {
            "mean": mean_step,
            "p50": percentile(times, 50),
            "p90": percentile(times, 90),
            "rank0_mean": statistics.fmean(times),
        },
        "max_mem_allocated_gb": float(mem[0].item()) / 1e9,
        "max_mem_reserved_gb": float(mem[1].item()) / 1e9,
        "gpu_total_mem_gb": props.total_memory / 1e9,
        "headroom_gb": (props.total_memory - float(mem[1].item())) / 1e9,
        "mfu": tok_per_s * fpt / (world * T4_FP16_PEAK_FLOPS),
        "flops_per_token": fpt,
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "loss_finite": all(math.isfinite(v) for v in losses),
        "skipped_steps_timed": skipped,
        "final_loss_scale": float(scaler.get_scale()),
        "sdpa_backend": sdpa,
        "amp": "fp16" if amp else "fp32",
        "gpu_name": props.name,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }


def worker_main(args: argparse.Namespace) -> int:
    from edgelm.training.distributed import cleanup, setup_distributed
    from edgelm.utils.config import load_config

    cfg = load_config(args.config, args.override)
    dist = setup_distributed(device="cuda")
    try:
        result = measure_point(
            cfg,
            dist,
            int(args.micro_bs),
            args.compile == "on",
            args.tokens_per_step,
            args.warmup_steps,
            args.timed_steps,
        )
        if dist.is_main:
            Path(args.result_file).write_text(json.dumps(result), encoding="utf-8")
    finally:
        cleanup()
    return 0


# --------------------------------------------------------------------------- driver


def _csv(text: str, cast=str) -> list:
    return [cast(x.strip()) for x in text.split(",") if x.strip()]


def _kill_tree(proc: subprocess.Popen) -> None:
    """SIGKILL ``proc`` and every descendant (torchrun puts workers in their own sessions)."""
    from kill_resume import kill_process_tree  # same directory

    kill_process_tree(proc.pid)


def run_point(args, world: int, micro_bs: int, compile_on: bool) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        result_file = Path(tmp) / "result.json"
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={world}",
            str(Path(__file__).resolve()),
            "--worker",
            "--config",
            str(args.config),
            "--micro-bs",
            str(micro_bs),
            "--compile",
            "on" if compile_on else "off",
            "--tokens-per-step",
            str(args.tokens_per_step),
            "--warmup-steps",
            str(args.warmup_steps),
            "--timed-steps",
            str(args.timed_steps),
            "--result-file",
            str(result_file),
        ]
        for o in args.override:
            cmd += ["--override", o]
        t0 = time.time()
        proc = subprocess.Popen(
            cmd,
            cwd=REPO_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        try:
            out, _ = proc.communicate(timeout=args.timeout_s)
            timed_out = False
        except subprocess.TimeoutExpired:
            _kill_tree(proc)
            out, _ = proc.communicate()
            timed_out = True
        wall = time.time() - t0
        if not timed_out and proc.returncode == 0 and result_file.is_file():
            point = json.loads(result_file.read_text(encoding="utf-8"))
        else:
            point = {
                "status": "timeout" if timed_out else failure_status(out or ""),
                "returncode": proc.returncode,
                "error_tail": (out or "")[-2000:],
                "world": world,
                "micro_bs": micro_bs,
                "compile": compile_on,
            }
        point["wall_s"] = round(wall, 1)
        return point


def driver_main(args: argparse.Namespace) -> int:
    from edgelm.utils.config import load_config

    cfg = load_config(args.config, args.override)
    name = Path(args.config).stem
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    run_meta = {
        "config": str(args.config),
        "overrides": list(args.override),
        "tokens_per_step": args.tokens_per_step,
        "warmup_steps": args.warmup_steps,
        "timed_steps": args.timed_steps,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    t_start = time.time()
    for world in _csv(args.world, int):
        for compile_on in [c == "on" for c in _csv(args.compile)]:
            for micro_bs in _csv(args.micro_bs, int):
                key = point_key(name, world, micro_bs, compile_on)
                try:
                    grad_accum_for(args.tokens_per_step, micro_bs, cfg.data.seq_len, world)
                except ValueError as exc:
                    point = {"status": "invalid", "error": str(exc)}
                else:
                    point = run_point(args, world, micro_bs, compile_on)
                existing = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else None
                out.write_text(
                    json.dumps(merge_results(existing, {key: point}, run_meta), indent=2) + "\n",
                    encoding="utf-8",
                )
                if point["status"] == "ok":
                    print(
                        f"[sweep] {key}: {point['tok_per_s']:,.0f} tok/s, "
                        f"step {point['step_time_s']['mean']:.2f} s, reserved "
                        f"{point['max_mem_reserved_gb']:.2f} GB, MFU {point['mfu']:.1%}, "
                        f"SDPA {point['sdpa_backend'].get('selected')} ({point['wall_s']} s)",
                        flush=True,
                    )
                else:
                    print(
                        f"[sweep] {key}: {point['status']} ({point.get('wall_s', 0)} s)", flush=True
                    )
    results = json.loads(out.read_text(encoding="utf-8"))
    chosen = choose_config(
        results, name, world=max(_csv(args.world, int)), max_reserved_gb=args.max_reserved_gb
    )
    print(
        f"[sweep] done in {(time.time() - t_start) / 60:.1f} min; fastest point within "
        f"{args.max_reserved_gb} GB reserved: {chosen}",
        flush=True,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--override", action="append", default=[])
    p.add_argument("--micro-bs", default="8,16,32,64")
    p.add_argument("--compile", default="off,on", help="comma list of off/on")
    p.add_argument("--world", default="1,2", help="driver: comma list of GPU counts")
    p.add_argument("--tokens-per-step", type=int, default=262_144)
    p.add_argument("--warmup-steps", type=int, default=10)
    p.add_argument("--timed-steps", type=int, default=20)
    p.add_argument("--timeout-s", type=float, default=1800.0, help="driver: per-point limit")
    p.add_argument("--max-reserved-gb", type=float, default=13.5)
    p.add_argument("--out", default=str(REPO_ROOT / "benchmarks/results/throughput_t4x2.json"))
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--result-file", help=argparse.SUPPRESS)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.worker:
        return worker_main(args)
    return driver_main(args)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.exit(main())
