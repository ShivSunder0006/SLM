"""ADR-023 change 3: word-order check (P8c-AC1, P8c-AC2), one run, no adjustment.

    python scripts/order_check.py --ckpt <step dir or ckpt root> --data-dir <data_dir> \\
        --out benchmarks/results/order_check.json [--report docs/order_check.md]

Each of the 40 items in ``benchmarks/steering/order_pairs.jsonl`` has a game-pool frame and
two clue sentences with the same words in a different order (or with a negation): ``clue_a``
should favour target a, ``clue_b`` target b. Scores are relative (ADR-023 change 2):
rel = s(clue + frame) - s(frame), with s = log P(a) - log P(b) at the frame's last position,
FP32. A context is right when rel > 0 for clue_a and rel < 0 for clue_b.

- P8c-AC1: the transformer is right in at least 70% of the 80 contexts.
- P8c-AC2: it gets both contexts right in at least 50% of the 40 items.

Before any scoring, the files are checked against their recorded sha256 and each item's two
contexts must tokenize to the same token multiset with the real tokenizer; otherwise the run
stops and scores nothing. The pre-registered 5-gram and the clue-aware baseline (train split
only) are scored on the same contexts to show they cannot tell the two clues apart.
Never reads val or test.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import sys
from collections import Counter
from pathlib import Path

import torch
from tokenizers import Tokenizer

from edgelm.data.shards import open_shard, read_offsets
from edgelm.evaluation.assoc import DocAssocScorer
from edgelm.evaluation.ngram import NGramScorer
from edgelm.evaluation.steering import TransformerScorer, leaks, target_id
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
DEFAULT_PAIRS = REPO / "benchmarks/steering/order_pairs.jsonl"
NGRAM_ORDER = 5
NGRAM_DISCOUNT = 0.75
THRESHOLDS = {"min_context_rate": 0.70, "min_item_rate": 0.50}  # ADR-023, pre-registered


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_pairs(path: Path) -> tuple[list[dict], str]:
    """Rows of the pairs file after checking it against its meta (and the pool's hash)."""
    meta = json.loads(path.with_name(path.stem + "_meta.json").read_text("utf-8"))
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if sha != meta["sha256"]:
        raise SystemExit(f"{path.name} does not match its meta sha256: refusing to score")
    pool_meta = path.with_name("game_pool_meta.json")
    if pool_meta.exists() and json.loads(pool_meta.read_text("utf-8"))["pool_sha256"] != meta.get(
        "game_pool_sha256"
    ):
        raise SystemExit("order pairs were drafted against a different game pool")
    rows = [json.loads(x) for x in path.read_text("utf-8").splitlines() if x.strip()]
    for r in rows:
        for c in (r["clue_a"], r["clue_b"]):
            if leaks(c, r["a"]) or leaks(c, r["b"]):
                raise SystemExit(f"{r['id']}: a clue leaks a target")
    return rows, sha


def contexts(r: dict) -> list[tuple[str, str]]:
    f = r["frame"]
    return [("none", f), ("clue_a", f"{r['clue_a']} {f}"), ("clue_b", f"{r['clue_b']} {f}")]


def check_same_tokens(rows: list[dict], tok) -> None:
    for r in rows:
        _, a, b = (tok.encode(t).ids for _, t in contexts(r))
        if Counter(a) != Counter(b):
            raise SystemExit(f"{r['id']}: the two clues tokenize differently: refusing to score")


def score(rows: list[dict], tok, scorer) -> list[dict]:
    flat, tg = [], []
    for r in rows:
        pair = (target_id(tok, r["a"]), target_id(tok, r["b"]))
        for _, text in contexts(r):
            flat.append(tok.encode(text).ids)
            tg.append(pair)
    lp = scorer(flat, tg)
    out = []
    for n, r in enumerate(rows):
        s0, sa, sb = (float(lp[3 * n + k, 0] - lp[3 * n + k, 1]) for k in range(3))
        out.append(
            {
                "id": r["id"],
                "template": r["template"],
                "s0": s0,
                "rel_a": sa - s0,
                "rel_b": sb - s0,
                "right_a": sa - s0 > 0,
                "right_b": sb - s0 < 0,
            }
        )
    return out


def summarize(scored: list[dict]) -> dict:
    ctx = [x["right_a"] for x in scored] + [x["right_b"] for x in scored]
    both = [x["right_a"] and x["right_b"] for x in scored]
    by_t: dict[str, list[dict]] = {}
    for x in scored:
        by_t.setdefault(x["template"], []).append(x)
    return {
        "n_items": len(scored),
        "context_rate": sum(ctx) / len(ctx),
        "item_rate": sum(both) / len(both),
        "mean_gap": sum(x["rel_a"] - x["rel_b"] for x in scored) / len(scored),
        "max_abs_pair_difference": max(abs(x["rel_a"] - x["rel_b"]) for x in scored),
        "by_template": {
            t: {
                "n_items": len(xs),
                "context_rate": sum(x["right_a"] + x["right_b"] for x in xs) / (2 * len(xs)),
                "item_rate": sum(x["right_a"] and x["right_b"] for x in xs) / len(xs),
            }
            for t, xs in sorted(by_t.items())
        },
    }


def acceptance(m: dict) -> dict:
    return {
        "P8c-AC1": m["context_rate"] >= THRESHOLDS["min_context_rate"],
        "P8c-AC2": m["item_rate"] >= THRESHOLDS["min_item_rate"],
        "thresholds": THRESHOLDS,
    }


def run(args) -> dict:
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device(args.device)
    ckpt = args.ckpt if is_complete(args.ckpt) else find_latest_complete(args.ckpt)
    if ckpt is None:
        raise SystemExit(f"no complete checkpoint under {args.ckpt}")
    cfg = load_config(ckpt / CONFIG_FILE)
    tok_dir = args.tokenizer_dir or args.data_dir / "tokenizer"
    tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))

    rows, pairs_sha = load_pairs(args.pairs)  # all checks before any model output
    check_same_tokens(rows, tok)
    for r in rows:
        target_id(tok, r["a"]), target_id(tok, r["b"])

    model = EdgeLMForCausalLM(cfg.model)
    load_weights(model, ckpt / MODEL_FILE)
    model.to(device).eval()
    scored_model = score(rows, tok, TransformerScorer(model, device, args.batch_size))
    m_model = summarize(scored_model)

    train = open_shard(args.data_dir / cfg.data.train_file)
    ctx_ids = [tok.encode(t).ids for r in rows for _, t in contexts(r)]
    ngram = NGramScorer(NGRAM_ORDER, NGRAM_DISCOUNT, cfg.model.vocab_size)
    ngram.fit(train, ctx_ids, chunk=args.chunk)
    targets = [target_id(tok, w) for r in rows for w in (r["a"], r["b"])]
    assoc = DocAssocScorer(ngram, cfg.model.vocab_size).fit(
        train, read_offsets(args.data_dir / cfg.data.train_file), targets, ctx_ids
    )
    scored_ngram, scored_assoc = score(rows, tok, ngram), score(rows, tok, assoc)

    meta = read_ckpt_meta(ckpt)
    result = {
        "format_version": 1,
        "adr": "ADR-023 change 3, pre-registered; one run, no adjustment",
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
            "train_tokens": int(len(train)),
            "tokenizer_sha256": file_sha256(tok_dir / "tokenizer.json"),
            "splits_read": ["train"],
        },
        "pairs": {"file": args.pairs.name, "sha256": pairs_sha, "n_items": len(rows)},
        "settings": {
            "score": "rel = s(clue + frame) - s(frame); s = log P(a) - log P(b), nats, FP32",
            "batch_size": args.batch_size,
            "ngram_order": NGRAM_ORDER,
            "ngram_discount": NGRAM_DISCOUNT,
        },
        "transformer": m_model,
        "acceptance": acceptance(m_model),
        "baselines": {
            "note": "same contexts; both see the same token multiset for clue_a and clue_b",
            "ngram": summarize(scored_ngram),
            "assoc": summarize(scored_assoc),
        },
        "per_item": {"transformer": scored_model, "ngram": scored_ngram, "assoc": scored_assoc},
    }
    write_json(args.out, result)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(render_report(result), encoding="utf-8")
    print(json.dumps(result["acceptance"], indent=2))
    return result


def render_report(r: dict) -> str:
    def pct(x):
        return f"{100 * x:.1f}%"

    m, a, th = r["transformer"], r["acceptance"], r["acceptance"]["thresholds"]
    bn, ba = r["baselines"]["ngram"], r["baselines"]["assoc"]

    def res(ok):
        return "pass" if ok else "**fail**"

    lines = [
        "# Word-order check (ADR-023 change 3)",
        "",
        f"Checkpoint step {r['checkpoint']['step']} (`{r['checkpoint']['sha256'][:12]}…`), "
        f"pairs `{r['pairs']['file']}` (`{r['pairs']['sha256'][:12]}…`, "
        f"{r['pairs']['n_items']} items). Relative scores, FP32. Pre-registered, one run.",
        "",
        "| Criterion | Threshold | Transformer | 5-gram | Clue-aware | Result |",
        "|---|---|---|---|---|---|",
        f"| P8c-AC1 contexts right | ≥ {pct(th['min_context_rate'])} | {pct(m['context_rate'])} | "
        f"{pct(bn['context_rate'])} | {pct(ba['context_rate'])} | {res(a['P8c-AC1'])} |",
        f"| P8c-AC2 items with both right | ≥ {pct(th['min_item_rate'])} | {pct(m['item_rate'])} | "
        f"{pct(bn['item_rate'])} | {pct(ba['item_rate'])} | {res(a['P8c-AC2'])} |",
        "",
        f"Largest score difference between an item's two clues: 5-gram "
        f"{bn['max_abs_pair_difference']:.2e}, clue-aware {ba['max_abs_pair_difference']:.2e} "
        "nats (both see the same tokens; a tie counts as a loss for one of the two contexts).",
        "",
        "| Template | items | contexts right | both right |",
        "|---|---|---|---|",
    ]
    for t, x in m["by_template"].items():
        lines.append(f"| {t} | {x['n_items']} | {pct(x['context_rate'])} | {pct(x['item_rate'])} |")
    lines.append("")
    return "\n".join(lines)


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--tokenizer-dir", type=Path)
    p.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--report", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--chunk", type=int, default=50_000_000, help="n-gram counting chunk (tokens)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    run(parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
