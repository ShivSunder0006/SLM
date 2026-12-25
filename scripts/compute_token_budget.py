"""Phase 7 token budget from the measured Phase 5 throughput (roadmap Phase 7, step 1).

    python scripts/compute_token_budget.py \\
        --throughput-json benchmarks/results/throughput_t4x2.json \\
        --config configs/edgelm_100m.yaml --data-meta benchmarks/results/phase2_full_meta.json \\
        [--effective-hours 16.5] [--safety 0.85] [--max-epochs 4] [--write]

- Picks the sweep point that matches the config: world 2, the config's micro_batch_size,
  grad_accum_steps and compile, status ok. Exactly one point must match.
- tokens_per_step = micro_batch_size x grad_accum_steps x 2 x seq_len.
- budget = min(max_epochs x train_tokens, floor(safety x tok_per_s x effective_hours x 3600)),
  rounded down to whole steps.
- Prints the steps, epochs, which cap applied, and an ETA per session at the measured rate and
  at ``max_session_hours``. ETAs are estimates: they assume the sweep rate holds for the run.
- ``--write`` rewrites only the ``total_tokens:`` line of the ``train:`` section (a line edit, so
  comments and order are kept) and prints the new config hash.

``--data-meta`` is the Phase 2 ``meta.json`` (``splits.train.n_tokens``). Needs no torch.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

from edgelm.utils.config import config_hash, load_config

WORLD = 2
TOTAL_TOKENS_COMMENT = (
    "Phase 7: min(4 epochs, 0.85 x tok/s x 16.5 h), scripts/compute_token_budget.py (ADR-020)"
)


def pick_throughput(
    sweep: dict[str, Any], micro_bs: int, grad_accum: int, compile_: bool, world: int = WORLD
) -> tuple[str, dict[str, Any]]:
    """The one ``status: ok`` sweep point with this world size, batch layout and compile flag."""
    matches = [
        (key, p)
        for key, p in sweep.get("points", {}).items()
        if p.get("status") == "ok"
        and p.get("world") == world
        and p.get("micro_bs") == micro_bs
        and p.get("grad_accum") == grad_accum
        and bool(p.get("compile")) == bool(compile_)
    ]
    if len(matches) != 1:
        raise ValueError(
            f"expected exactly one ok sweep point for world={world} micro_bs={micro_bs} "
            f"grad_accum={grad_accum} compile={compile_}, found {[k for k, _ in matches]}"
        )
    return matches[0]


def token_budget(
    train_tokens: int,
    tok_per_s: float,
    tokens_per_step: int,
    effective_hours: float,
    safety: float,
    max_epochs: float,
) -> dict[str, Any]:
    if train_tokens <= 0 or tok_per_s <= 0 or tokens_per_step <= 0:
        raise ValueError("train_tokens, tok_per_s and tokens_per_step must be positive")
    epoch_cap = int(max_epochs * train_tokens)
    time_cap = math.floor(safety * tok_per_s * effective_hours * 3600)
    budget = min(epoch_cap, time_cap)
    steps = budget // tokens_per_step
    total_tokens = steps * tokens_per_step
    return {
        "train_tokens": train_tokens,
        "tok_per_s": tok_per_s,
        "tokens_per_step": tokens_per_step,
        "effective_hours": effective_hours,
        "safety": safety,
        "max_epochs": max_epochs,
        "epoch_cap_tokens": epoch_cap,
        "time_cap_tokens": time_cap,
        "binding_cap": "epochs" if epoch_cap <= time_cap else "time",
        "total_steps": steps,
        "total_tokens": total_tokens,
        "epochs": total_tokens / train_tokens,
        "train_hours_at_tok_per_s": total_tokens / tok_per_s / 3600,
    }


def session_plan(
    total_steps: int, tokens_per_step: int, tok_per_s: float, max_session_hours: float
) -> list[dict[str, Any]]:
    """Projected start/end step of each session if every session trains ``max_session_hours``."""
    per_session = int(tok_per_s * max_session_hours * 3600 // tokens_per_step)
    if per_session <= 0:
        raise ValueError("a session would train no steps")
    plan, start = [], 0
    while start < total_steps:
        end = min(total_steps, start + per_session)
        plan.append(
            {
                "session": chr(ord("A") + len(plan)),
                "start_step": start,
                "end_step": end,
                "train_hours": (end - start) * tokens_per_step / tok_per_s / 3600,
            }
        )
        start = end
    return plan


_TOTAL_RE = re.compile(r"^(\s+)total_tokens:\s*[^#\s]+(\s*#.*)?$")


def write_total_tokens(text: str, total_tokens: int, comment: str = TOTAL_TOKENS_COMMENT) -> str:
    """Replace the value (and comment) of the one ``total_tokens:`` line under ``train:``."""
    lines = text.splitlines(keepends=True)
    section, hits = None, []
    for i, line in enumerate(lines):
        if line.strip() and not line[0].isspace() and line.rstrip().endswith(":"):
            section = line.strip()[:-1]
        if section == "train" and _TOTAL_RE.match(line.rstrip("\r\n")):
            hits.append(i)
    if len(hits) != 1:
        raise ValueError(f"expected one train.total_tokens line, found {len(hits)}")
    i = hits[0]
    raw = lines[i]
    eol = raw[len(raw.rstrip("\r\n")) :]
    indent = _TOTAL_RE.match(raw.rstrip("\r\n")).group(1)
    lines[i] = f"{indent}total_tokens: {total_tokens}  # {comment}{eol}"
    return "".join(lines)


def train_tokens_from_meta(meta: dict[str, Any]) -> int:
    try:
        return int(meta["splits"]["train"]["n_tokens"])
    except (KeyError, TypeError) as exc:
        raise ValueError("data meta has no splits.train.n_tokens") from exc


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--throughput-json", required=True, type=Path)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--data-meta", required=True, type=Path)
    p.add_argument("--effective-hours", type=float, default=16.5)
    p.add_argument("--safety", type=float, default=0.85)
    p.add_argument("--max-epochs", type=float, default=4)
    p.add_argument("--write", action="store_true", help="update train.total_tokens in --config")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    t = cfg.train
    sweep = json.loads(args.throughput_json.read_text(encoding="utf-8"))
    key, point = pick_throughput(sweep, t.micro_batch_size, t.grad_accum_steps, t.compile)
    tokens_per_step = t.micro_batch_size * t.grad_accum_steps * WORLD * cfg.data.seq_len
    if point.get("tokens_per_step") not in (None, tokens_per_step):
        raise ValueError(f"sweep point {key} has tokens_per_step {point['tokens_per_step']}")
    train_tokens = train_tokens_from_meta(json.loads(args.data_meta.read_text(encoding="utf-8")))
    b = token_budget(
        train_tokens,
        float(point["tok_per_s"]),
        tokens_per_step,
        args.effective_hours,
        args.safety,
        args.max_epochs,
    )
    b["sweep_point"] = key
    b["sessions"] = session_plan(
        b["total_steps"], tokens_per_step, b["tok_per_s"], t.max_session_hours
    )
    print(json.dumps(b, indent=2))
    print(
        f"[budget] {b['total_steps']:,} steps x {tokens_per_step:,} = {b['total_tokens']:,} "
        f"tokens = {b['epochs']:.4f} epochs ({b['binding_cap']} cap); "
        f"~{b['train_hours_at_tok_per_s']:.2f} h of training at {b['tok_per_s']:,.0f} tok/s "
        f"[ESTIMATE], {len(b['sessions'])} session(s) of <= {t.max_session_hours} h"
    )
    if args.write:
        text = args.config.read_bytes().decode("utf-8")  # keeps the file's line endings
        args.config.write_bytes(write_total_tokens(text, b["total_tokens"]).encode("utf-8"))
        new_cfg = load_config(args.config)
        if new_cfg.train.total_tokens != b["total_tokens"]:
            raise RuntimeError("write failed: the config does not load the new total_tokens")
        print(f"[budget] wrote train.total_tokens={b['total_tokens']} to {args.config}")
        print(f"[budget] config_hash={config_hash(new_cfg)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
