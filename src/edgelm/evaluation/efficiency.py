"""Inference efficiency on one GPU (Phase 8): prefill, naive decode, peak memory.

Every timing warms up first and brackets the timed region with ``torch.cuda.synchronize``
(a no-op on CPU). Inputs are random token ids from a seeded generator.

The naive decode recomputes the whole context for every new token (no KV cache), exactly like
:func:`edgelm.inference.generate.generate`. It is **not representative** of deployment decode
speed (llama.cpp keeps a KV cache); it only bounds what the reference generator can do.
"""

from __future__ import annotations

import time

import torch


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _autocast(device: torch.device, amp: str):
    return torch.autocast(
        device_type=device.type,
        dtype=torch.float16,
        enabled=amp == "fp16" and device.type == "cuda",
    )


def _random_ids(model, batch: int, seq_len: int, device: torch.device, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(3, model.config.vocab_size, (batch, seq_len), generator=g).to(device)


@torch.no_grad()
def prefill_tok_per_s(
    model: torch.nn.Module,
    batch: int = 1,
    seq_len: int = 512,
    iters: int = 20,
    warmup: int = 5,
    device: torch.device | str = "cpu",
    amp: str = "fp16",
    seed: int = 0,
) -> dict:
    """Forward passes over ``batch x seq_len`` tokens: tokens/s and ms per pass."""
    device = torch.device(device)
    model.eval()
    x = _random_ids(model, batch, seq_len, device, seed)
    with _autocast(device, amp):
        for _ in range(warmup):
            model(x)
        _sync(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            model(x)
        _sync(device)
    dt = time.perf_counter() - t0
    return {
        "tok_per_s": batch * seq_len * iters / dt,
        "ms_per_pass": 1000 * dt / iters,
        "batch": batch,
        "seq_len": seq_len,
        "iters": iters,
        "amp": amp,
    }


@torch.no_grad()
def naive_decode_tok_per_s(
    model: torch.nn.Module,
    prompt_len: int = 128,
    new_tokens: int = 128,
    iters: int = 3,
    warmup: int = 1,
    device: torch.device | str = "cpu",
    amp: str = "fp16",
    seed: int = 0,
) -> dict:
    """Greedy decode without a KV cache (full recompute per token), batch 1: new tokens/s."""
    device = torch.device(device)
    if not (0 < prompt_len and prompt_len + new_tokens <= model.config.max_seq_len):
        raise ValueError("prompt_len + new_tokens must fit in the model's context")
    model.eval()
    prompt = _random_ids(model, 1, prompt_len, device, seed)

    def run() -> None:
        ids = prompt
        for _ in range(new_tokens):
            logits, _ = model(ids)
            ids = torch.cat([ids, logits[:, -1:, :].argmax(-1)], dim=1)

    with _autocast(device, amp):
        for _ in range(warmup):
            run()
        _sync(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            run()
        _sync(device)
    dt = time.perf_counter() - t0
    return {
        "tok_per_s": new_tokens * iters / dt,
        "ms_per_token": 1000 * dt / (new_tokens * iters),
        "prompt_len": prompt_len,
        "new_tokens": new_tokens,
        "iters": iters,
        "amp": amp,
        "kv_cache": False,
        "note": "naive decode without a KV cache: not representative of deployment speed",
    }


def reset_peak(device: torch.device | str) -> None:
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def peak_mem_gb(device: torch.device | str = "cpu") -> dict:
    """Peak allocated and reserved CUDA memory since the last reset (GB = 1e9 bytes)."""
    device = torch.device(device)
    if device.type != "cuda":
        return {"allocated_gb": None, "reserved_gb": None, "note": "CPU: not measured"}
    return {
        "allocated_gb": torch.cuda.max_memory_allocated(device) / 1e9,
        "reserved_gb": torch.cuda.max_memory_reserved(device) / 1e9,
    }
