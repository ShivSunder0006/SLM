"""Fixed-seed story generations and their quality metrics (Phase 8).

Modes: greedy, plus sampling (temperature 0.8, top-k 40, top-p 0.95) at seeds 0, 1 and 2. Each
sampled generation has its own ``torch.Generator`` seeded with ``seed * 1_000_000 + prompt
index``, so a sample depends only on (seed, prompt), never on the order of the run. Generation
uses :func:`edgelm.inference.generate.generate` (no KV cache) and stops after EOS or
``max_new_tokens``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import torch

from edgelm.evaluation.diversity import distinct_n, rep_n, words
from edgelm.inference.generate import generate
from edgelm.tokenizer.special_tokens import EOS_ID

GREEDY = "greedy"
SAMPLED = "sampled"
DEFAULT_MODES: tuple[tuple[str, int | None], ...] = (
    (GREEDY, None),
    (SAMPLED, 0),
    (SAMPLED, 1),
    (SAMPLED, 2),
)
SEED_STRIDE = 1_000_000


def sample_seed(seed: int, prompt_index: int) -> int:
    return seed * SEED_STRIDE + prompt_index


def _prompt_fields(p, i: int) -> tuple[str, str]:
    if isinstance(p, str):
        return f"p{i:02d}", p
    return str(p["id"]), str(p["prompt"])


@torch.no_grad()
def run_generations(
    model: torch.nn.Module,
    tokenizer,
    prompts: Sequence,
    modes: Sequence[tuple[str, int | None]] = DEFAULT_MODES,
    temperature: float = 0.8,
    top_k: int | None = 40,
    top_p: float | None = 0.95,
    max_new_tokens: int = 300,
    device: torch.device | str = "cpu",
    progress: Callable[[int, int], None] | None = None,
) -> list[dict]:
    """One generation per (mode, prompt). ``prompts`` are strings or ``{"id", "prompt"}`` dicts.

    Returns dicts ``prompt_id, mode, seed, sample_seed, text, n_tokens, hit_eos, prompt_tokens``:
    ``text`` is the decoded continuation without special tokens, ``n_tokens`` counts the new
    tokens including the EOS, and ``hit_eos`` says whether generation ended with EOS.
    """
    device = torch.device(device)
    model.eval()
    out = []
    total = len(modes) * len(prompts)
    for mode, seed in modes:
        if mode not in (GREEDY, SAMPLED):
            raise ValueError(f"unknown mode {mode!r}")
        if mode == SAMPLED and seed is None:
            raise ValueError("sampled modes need a seed")
        for i, p in enumerate(prompts):
            pid, text = _prompt_fields(p, i)
            ids = torch.tensor([tokenizer.encode(text).ids], device=device)  # BOS prepended
            gen = None
            s_seed = None
            if mode == SAMPLED:
                s_seed = sample_seed(int(seed), i)
                gen = torch.Generator(device=device).manual_seed(s_seed)
            full = generate(
                model,
                ids,
                max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                generator=gen,
                greedy=mode == GREEDY,
            )
            new = full[0, ids.shape[1] :].tolist()
            out.append(
                {
                    "prompt_id": pid,
                    "mode": mode,
                    "seed": seed,
                    "sample_seed": s_seed,
                    "text": tokenizer.decode(new, skip_special_tokens=True),
                    "n_tokens": len(new),
                    "hit_eos": bool(new) and new[-1] == EOS_ID,
                    "prompt_tokens": int(ids.shape[1]),
                }
            )
            if progress is not None:
                progress(len(out), total)
    return out


def text_metrics(texts: Sequence[str], n_tokens: Sequence[int], hit_eos: Sequence[bool]) -> dict:
    """distinct-1/2/3 (corpus level), mean rep-4, EOS rate and mean length of a set of texts."""
    if not texts:
        raise ValueError("no texts")
    return {
        "n": len(texts),
        "distinct_1": distinct_n(texts, 1),
        "distinct_2": distinct_n(texts, 2),
        "distinct_3": distinct_n(texts, 3),
        "rep_4_mean": float(np.mean([rep_n(t, 4) for t in texts])),
        "eos_rate": float(np.mean(hit_eos)),
        "mean_tokens": float(np.mean(n_tokens)),
        "mean_words": float(np.mean([len(words(t)) for t in texts])),
    }


def mode_key(mode: str, seed: int | None) -> str:
    return GREEDY if mode == GREEDY else f"{SAMPLED}_seed{seed}"


def summarize(gens: Sequence[dict]) -> dict:
    """Metrics per mode (``greedy``, ``sampled_seed<k>``) plus ``sampled_all`` (seeds pooled)."""
    groups: dict[str, list[dict]] = {}
    for g in gens:
        groups.setdefault(mode_key(g["mode"], g["seed"]), []).append(g)
    sampled = [g for g in gens if g["mode"] == SAMPLED]
    if len({g["seed"] for g in sampled}) > 1:
        groups["sampled_all"] = sampled
    return {
        k: text_metrics(
            [g["text"] for g in v], [g["n_tokens"] for g in v], [g["hit_eos"] for g in v]
        )
        for k, v in groups.items()
    }
