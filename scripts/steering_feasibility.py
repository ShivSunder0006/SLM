"""Phase 8b: Tug of Words feasibility on the base model (ADR-022, roadmap Phase 8b).

    python scripts/steering_feasibility.py --ckpt <step dir or ckpt root> --data-dir <data_dir> \\
        --out benchmarks/results/steering_feasibility.json [--report docs/steering_feasibility.md]

Scores every context of every triple in ``benchmarks/steering/frames.jsonl`` with the
transformer (FP32) and with a count-based n-gram baseline fitted on the **train** split, then
writes metrics, P8b-AC1..4 and per-triple scores. Never reads val or test. The n-gram order and
discount are fixed by the defaults below before any run; changing them is recorded in the JSON.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer

from edgelm.data.shards import open_shard, read_offsets
from edgelm.evaluation.assoc import DocAssocScorer
from edgelm.evaluation.ngram import NGramScorer
from edgelm.evaluation.steering import (
    BALANCE_LIMIT,
    TransformerScorer,
    acceptance,
    balance_ranking,
    contexts_for,
    metrics,
    score_triples,
    target_id,
    validate_triples,
)
from edgelm.model.transformer import EdgeLMForCausalLM
from edgelm.model.weights_io import load_weights
from edgelm.training.checkpoint import (
    CONFIG_FILE,
    MODEL_FILE,
    file_sha256,
    find_latest_complete,
    git_commit,
    is_complete,
    read_ckpt_meta,
)
from edgelm.utils.config import config_hash, load_config

REPO = Path(__file__).resolve().parents[1]
DEFAULT_FRAMES = REPO / "benchmarks/steering/frames.jsonl"
NGRAM_ORDER = 5
NGRAM_DISCOUNT = 0.75


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_frames(path: Path) -> list[dict]:
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    validate_triples(rows)
    return rows


def run(args) -> dict:
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device(args.device)
    ckpt = args.ckpt if is_complete(args.ckpt) else find_latest_complete(args.ckpt)
    if ckpt is None:
        raise SystemExit(f"no complete checkpoint under {args.ckpt}")
    cfg = load_config(ckpt / CONFIG_FILE)
    model = EdgeLMForCausalLM(cfg.model)
    load_weights(model, ckpt / MODEL_FILE)
    model.to(device).eval()
    tok_dir = args.tokenizer_dir or args.data_dir / "tokenizer"
    tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))

    rows = load_frames(args.frames)
    for r in rows:  # single tokens with the real tokenizer, before any scoring
        for w in (r["a"], r["b"]):
            target_id(tok, w)

    t_model = TransformerScorer(model, device, args.batch_size)
    scored_model = score_triples(rows, tok, t_model)
    m_model = metrics(scored_model)
    balanced = {tr["id"] for tr in scored_model if abs(tr["contexts"][0]["score"]) <= BALANCE_LIMIT}

    train = open_shard(args.data_dir / cfg.data.train_file)
    contexts = [tok.encode(text).ids for r in rows for _, _, text in contexts_for(r)]
    ngram = NGramScorer(args.ngram_order, args.ngram_discount, cfg.model.vocab_size)
    ngram.fit(train, contexts, chunk=args.chunk)
    scored_ngram = score_triples(rows, tok, ngram)
    m_ngram = metrics(scored_ngram, balanced_ids=balanced)
    m_ngram_own = metrics(scored_ngram)

    # Supplementary (ADR-022 addendum, not an acceptance criterion): a clue-aware baseline.
    target_ids = [target_id(tok, w) for r in rows for w in (r["a"], r["b"])]
    assoc = DocAssocScorer(ngram, cfg.model.vocab_size).fit(
        train, read_offsets(args.data_dir / cfg.data.train_file), target_ids, contexts
    )
    scored_assoc = score_triples(rows, tok, assoc)
    m_assoc = metrics(scored_assoc, balanced_ids=balanced)

    train_counts = {}
    for r in rows:
        ids = tok.encode(r["frame"]).ids
        train_counts[r["id"]] = {
            r["a"]: ngram.counts(ids, target_id(tok, r["a"])),
            r["b"]: ngram.counts(ids, target_id(tok, r["b"])),
        }

    meta = read_ckpt_meta(ckpt)
    result = {
        "format_version": 1,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "env": {
            "device": str(device),
            "torch": torch.__version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "git_commit": git_commit(),
        },
        "checkpoint": {
            "path": str(ckpt),
            "step": meta.get("step"),
            "sha256": file_sha256(ckpt / MODEL_FILE),
            "config_hash": config_hash(cfg),
        },
        "data": {
            "train_file": cfg.data.train_file,
            "train_tokens": int(len(train)),
            "meta_sha256": file_sha256(args.data_dir / cfg.data.meta_file),
            "tokenizer_sha256": file_sha256(tok_dir / "tokenizer.json"),
            "splits_read": ["train"],
        },
        "frames": {
            "file": args.frames.name,
            "sha256": hashlib.sha256(args.frames.read_bytes()).hexdigest(),
            "n_triples": len(rows),
            "contexts_per_triple": len(contexts_for(rows[0])),
        },
        "settings": {
            "score": "log P(a) - log P(b) at the frame's last position, nats, FP32",
            "balance_limit": BALANCE_LIMIT,
            "ngram_order": args.ngram_order,
            "ngram_discount": args.ngram_discount,
            "ngram_defaults_changed": (args.ngram_order, args.ngram_discount)
            != (NGRAM_ORDER, NGRAM_DISCOUNT),
            "batch_size": args.batch_size,
        },
        "transformer": m_model,
        "ngram_on_transformer_balanced": m_ngram,
        "ngram_on_own_balanced": m_ngram_own,
        "acceptance": acceptance(m_model, m_ngram),
        "supplementary_assoc": {
            "label": "supplementary, not pre-registered as an AC: n-gram + story co-occurrence",
            "definition": "ngram log-odds + sum over distinct context tokens w of "
            "log((D(w,a)+1)/(D(a)+2)) - log((D(w,b)+1)/(D(b)+2)); D = train story counts",
            "on_transformer_balanced": m_assoc,
            "far_win_advantage_transformer_minus_assoc": (
                None
                if m_model["far_win_rate"] is None or m_assoc["far_win_rate"] is None
                else m_model["far_win_rate"] - m_assoc["far_win_rate"]
            ),
        },
        "balance": balance_ranking(scored_model),
        "train_counts_after_frame": train_counts,
        "per_triple": {"transformer": scored_model, "ngram": scored_ngram, "assoc": scored_assoc},
    }
    write_json(args.out, result)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(render_report(result, args.out), encoding="utf-8")
    print(json.dumps(result["acceptance"], indent=2))
    return result


def _pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _num(x, nd=3) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def render_report(r: dict, out: Path) -> str:
    """``docs/steering_feasibility.md`` from the result JSON (no number typed by hand)."""
    a, mt, mn = r["acceptance"], r["transformer"], r["ngram_on_transformer_balanced"]
    sa = r["supplementary_assoc"]["on_transformer_balanced"]
    th = a["thresholds"]

    def mark(ok):
        return "pass" if ok else "**fail**"

    lines = [
        "# Phase 8b: Tug of Words feasibility (ADR-022)",
        "",
        f"Rendered from `{out.as_posix()}`. Checkpoint step {r['checkpoint']['step']} "
        f"(`{r['checkpoint']['sha256'][:12]}…`), frames `{r['frames']['file']}` "
        f"(`{r['frames']['sha256'][:12]}…`, {r['frames']['n_triples']} triples, AI-drafted before "
        "any scoring). The n-gram baseline is fitted on the train split only "
        f"(order {r['settings']['ngram_order']}, discount {r['settings']['ngram_discount']}).",
        "",
        "| Criterion | Threshold | Transformer | n-gram (same triples) | Result |",
        "|---|---|---|---|---|",
        f"| P8b-AC1 balanced triples | ≥ {th['min_balanced']} | {mt['n_balanced']} | "
        f"{r['ngram_on_own_balanced']['n_balanced']} (own) | {mark(a['P8b-AC1'])} |",
        f"| P8b-AC2 clue moves score | ≥ {_pct(th['min_move_rate'])} | {_pct(mt['move_rate'])} | "
        f"{_pct(mn['move_rate'])} | {mark(a['P8b-AC2'])} |",
        f"| P8b-AC2 clue makes target win | ≥ {_pct(th['min_win_rate'])} | {_pct(mt['win_rate'])} "
        f"| {_pct(mn['win_rate'])} | (with the row above) |",
        f"| P8b-AC3 last clue wins | ≤ {_pct(th['max_last_clue_win_rate'])} | "
        f"{_pct(mt['last_clue_win_rate'])} | {_pct(mn['last_clue_win_rate'])} | "
        f"{mark(a['P8b-AC3'])} |",
        f"| P8b-AC4 win rate with fillers | advantage ≥ "
        f"{_pct(th['min_long_range_advantage'])} | {_pct(mt['far_win_rate'])} | "
        f"{_pct(mn['far_win_rate'])} | {mark(a['P8b-AC4'])} (advantage "
        f"{_pct(a['long_range_advantage'])}) |",
        "",
        f"Mean swing per clue (nats): transformer {_num(mt['mean_swing'])}, n-gram "
        f"{_num(mn['mean_swing'])}; neutral clues: transformer {_num(mt['mean_neutral_swing'])}.",
        "",
        "The pre-registered n-gram sees only the last 4 tokens, which lie inside the frame, so it "
        "cannot see any clue. The supplementary baseline below adds story-level co-occurrence "
        "(train split) and can; it is **not** an acceptance criterion.",
        "",
        "| Supplementary (same triples) | move | win | win with fillers | last clue wins |",
        "|---|---|---|---|---|",
        f"| clue-aware n-gram + co-occurrence | {_pct(sa['move_rate'])} | {_pct(sa['win_rate'])} | "
        f"{_pct(sa['far_win_rate'])} | {_pct(sa['last_clue_win_rate'])} |",
        "",
        "## Most and least balanced triples (no clue)",
        "",
        "| Triple | a | b | score (nats) |",
        "|---|---|---|---|",
    ]
    for row in r["balance"]["most_balanced"] + r["balance"]["least_balanced"]:
        lines.append(f"| {row['id']} | {row['a']} | {row['b']} | {row['score']:+.3f} |")
    lines.append("")
    return "\n".join(lines)


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--tokenizer-dir", type=Path)
    p.add_argument("--frames", type=Path, default=DEFAULT_FRAMES)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--report", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--ngram-order", type=int, default=NGRAM_ORDER)
    p.add_argument("--ngram-discount", type=float, default=NGRAM_DISCOUNT)
    p.add_argument("--chunk", type=int, default=50_000_000, help="n-gram counting chunk (tokens)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    run(parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
