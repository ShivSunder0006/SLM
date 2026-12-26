"""Build the Tug of Words game pool from the Phase 8b runs (ADR-023, change 1; post hoc).

The pool is every triple that a Phase 8b run measured as balanced with no clue
(|s0| <= ln 4, transformer, step_8170, FP32). Nothing is chosen by hand: the script
reads each run's result JSON, checks that its frames file is the one that was scored
(sha256) and that all runs used the same checkpoint, then writes the pool and its meta.

    python scripts/build_game_pool.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

BALANCE_LIMIT = math.log(4.0)  # same rule as edgelm.evaluation.steering (torch-free copy)
REPO = Path(__file__).resolve().parents[1]
DEFAULT_RUNS = [
    (
        "phase8b_run1",
        "benchmarks/results/phase8b_run1/steering_feasibility.json",
        "benchmarks/steering/frames.jsonl",
    ),
    (
        "phase8b_run2",
        "benchmarks/results/phase8b_run2/steering_feasibility.json",
        "benchmarks/steering/frames_v2.jsonl",
    ),
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_pool(runs: list[tuple[str, Path, Path]]) -> tuple[list[dict], dict]:
    pool, per_run, ckpt = [], [], None
    seen_ids, seen_pairs = set(), set()
    for name, result_path, frames_path in runs:
        result = json.loads(result_path.read_text(encoding="utf-8"))
        frames_sha = sha256(frames_path)
        if frames_sha != result["frames"]["sha256"]:
            raise ValueError(f"{name}: {frames_path.name} is not the file that was scored")
        if ckpt is None:
            ckpt = result["checkpoint"]["sha256"]
        elif result["checkpoint"]["sha256"] != ckpt:
            raise ValueError(f"{name}: different checkpoint from the earlier runs")
        frames = {}
        for line in frames_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                frames[row["id"]] = row
        n_balanced = 0
        for tr in result["per_triple"]["transformer"]:
            none = tr["contexts"][0]
            if none["kind"] != "none":
                raise ValueError(f"{name}/{tr['id']}: first context is not the no-clue one")
            if abs(none["score"]) > BALANCE_LIMIT:
                continue
            row = frames[tr["id"]]
            if (row["a"], row["b"]) != (tr["a"], tr["b"]):
                raise ValueError(f"{name}/{tr['id']}: targets differ from the frames file")
            pair = frozenset((row["a"], row["b"]))
            if tr["id"] in seen_ids or pair in seen_pairs:
                raise ValueError(f"{name}/{tr['id']}: duplicate id or pair in the pool")
            seen_ids.add(tr["id"])
            seen_pairs.add(pair)
            pool.append({**row, "source_run": name, "s0": none["score"]})
            n_balanced += 1
        per_run.append(
            {
                "run": name,
                "result": result_path.as_posix(),
                "frames": frames_path.as_posix(),
                "frames_sha256": frames_sha,
                "n_triples": len(result["per_triple"]["transformer"]),
                "n_balanced": n_balanced,
            }
        )
    meta = {
        "adr": "ADR-023 change 1 (post hoc: chosen after Phase 8b was scored)",
        "rule": "transformer |s0| <= ln 4 with no clue; every such triple, none by hand",
        "balance_limit": BALANCE_LIMIT,
        "checkpoint_sha256": ckpt,
        "runs": per_run,
        "n_pool": len(pool),
    }
    return pool, meta


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=REPO / "benchmarks/steering/game_pool.jsonl")
    args = ap.parse_args(argv)
    runs = [(n, REPO / r, REPO / f) for n, r, f in DEFAULT_RUNS]
    pool, meta = build_pool(runs)
    for r in meta["runs"]:  # repo-relative paths in the meta
        r["result"] = Path(r["result"]).relative_to(REPO).as_posix()
        r["frames"] = Path(r["frames"]).relative_to(REPO).as_posix()
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in pool)
    args.out.write_bytes(text.encode("utf-8"))
    meta["pool_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    meta_path = args.out.with_name(args.out.stem + "_meta.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"{meta['n_pool']} triples -> {args.out} (sha256 {meta['pool_sha256'][:12]}…)")


if __name__ == "__main__":
    main()
