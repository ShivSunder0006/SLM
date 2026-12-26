"""GGUF-vs-PyTorch logit parity (Phase 9 step 6, P9-AC4).

Reference: EdgeLM with weights rounded to FP16 and back, FP32 compute. Candidate: llama.cpp on
CPU through ``tools/edgelm_logits`` (all positions, exact token ids; ADR-024). Thresholds are
pre-registered in the roadmap and live only here.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

THRESHOLDS = {"min_top1": 0.99, "max_mean_kl": 1e-3, "max_abs": 0.1}  # P9-AC4, never loosened
REPO = Path(__file__).resolve().parents[3]
DEFAULT_TOOL = REPO / "build" / "llamacpp" / "bin" / "edgelm-logits"


@torch.no_grad()
def torch_logits_fp16_weights(model: torch.nn.Module, tokens: np.ndarray) -> np.ndarray:
    """FP32 logits ``[n, T, V]`` with every weight rounded to FP16 (on a copy of ``model``)."""
    import copy

    m = copy.deepcopy(model).float().eval()
    for p in m.parameters():
        p.copy_(p.half().float())
    logits, _ = m(torch.as_tensor(tokens, dtype=torch.long))
    return logits.float().numpy()


def write_ragged(path: Path, seqs) -> None:
    lens = np.array([len(x) for x in seqs], dtype=np.int32)
    flat = np.concatenate([np.asarray(x, dtype=np.int32) for x in seqs]) if len(seqs) else []
    with open(path, "wb") as f:
        np.array([len(seqs)], dtype=np.int32).tofile(f)
        lens.tofile(f)
        np.asarray(flat, dtype=np.int32).tofile(f)


def read_ragged(path: Path) -> list[list[int]]:
    a = np.fromfile(path, dtype=np.int32)
    n = int(a[0])
    lens, flat = a[1 : 1 + n], a[1 + n :]
    out, i = [], 0
    for ln in lens:
        out.append(flat[i : i + ln].tolist())
        i += ln
    return out


def run_tool(mode: str, gguf, seqs, tool=DEFAULT_TOOL, threads: int = 4, max_new: int = 300):
    """Run ``tools/edgelm_logits`` in ``mode`` (all | last | greedy) on token sequences."""
    with tempfile.TemporaryDirectory() as d:
        inp, out = Path(d) / "in.bin", Path(d) / "out.bin"
        write_ragged(inp, seqs)
        cmd = [str(tool), mode, str(gguf), str(inp), str(out), str(threads), str(max_new)]
        subprocess.run(cmd, check=True, capture_output=True)
        if mode == "greedy":
            return read_ragged(out)
        return np.fromfile(out, dtype=np.float32)


def llamacpp_logits(
    gguf: str | Path, tokens: np.ndarray, tool: str | Path = DEFAULT_TOOL, threads: int = 4
) -> np.ndarray:
    """All-position logits ``[n, T, V]`` for a rectangular batch of token ids."""
    n, t = tokens.shape
    flat = run_tool("all", gguf, list(tokens), tool, threads)
    return flat.reshape(n, t, -1)


def llamacpp_last_logits(gguf, seqs, tool=DEFAULT_TOOL, threads: int = 4) -> np.ndarray:
    """Last-position logits ``[n, V]`` for sequences of any lengths."""
    return run_tool("last", gguf, seqs, tool, threads).reshape(len(seqs), -1)


def _log_softmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    x = x - x.max(axis=-1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))


def compare(ref: np.ndarray, cand: np.ndarray) -> dict:
    """Top-1 agreement, mean KL(ref ‖ cand) per token (nats), max and mean |Δlogit|."""
    if ref.shape != cand.shape:
        raise ValueError(f"shape mismatch {ref.shape} vs {cand.shape}")
    lr, lc = _log_softmax(ref), _log_softmax(cand)
    kl = (np.exp(lr) * (lr - lc)).sum(axis=-1)
    d = np.abs(ref.astype(np.float64) - cand.astype(np.float64))
    res = {
        "n_positions": int(np.prod(ref.shape[:-1])),
        "top1_agreement": float((ref.argmax(-1) == cand.argmax(-1)).mean()),
        "mean_kl": float(kl.mean()),
        "max_kl": float(kl.max()),
        "max_abs": float(d.max()),
        "mean_abs": float(d.mean()),
    }
    res["pass"] = (
        res["top1_agreement"] >= THRESHOLDS["min_top1"]
        and res["mean_kl"] <= THRESHOLDS["max_mean_kl"]
        and res["max_abs"] <= THRESHOLDS["max_abs"]
    )
    res["thresholds"] = THRESHOLDS
    return res
