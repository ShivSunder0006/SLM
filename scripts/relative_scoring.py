"""Relative scoring on the game pool (ADR-023 change 2; post hoc, 0 GPU-h).

A round's score is the change from its no-clue score, rel = s - s0, so every round
starts at 0. Everything is recomputed from the per-context scores stored in the Phase 8b
run JSONs: no model is run. For each scorer (transformer, pre-registered 5-gram,
supplementary clue-aware baseline) on the pool triples it reports:

- win_rate: a clue for a gives rel > 0 (for b, rel < 0). With relative scoring this is the
  same event as P8b "move".
- far_win_rate: the same with two filler sentences between the clue and the frame.
- last_clue_win_rate: with both clues, the last one wins (rel sign follows the last clue).
- neutral_flip_rate: share of neutral clues with |rel| > ln 2 (a neutral clue that tilts the
  odds by more than 2:1 would feel unfair in play).
- mean_swing, mean_neutral_swing: mean |rel| for target and neutral clues.

The raw-score rates from the run JSONs are shown beside them for the same triples.

    python scripts/relative_scoring.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
NEUTRAL_LIMIT = math.log(2.0)
SCORERS = ("transformer", "ngram", "assoc")
ROWS = ("transformer", "ngram", "transformer_on_assoc_triples", "assoc")


def _rate(xs: list[bool]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def by_kind(tr: dict) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for c in sorted(tr["contexts"], key=lambda c: (c["kind"], c["i"])):
        out.setdefault(c["kind"], []).append(c["score"])
    return out


def rates(triples: list[dict], relative: bool) -> dict:
    win, far, last, swing, nswing, nflip = [], [], [], [], [], []
    for tr in triples:
        k = by_kind(tr)
        s0 = k["none"][0]
        z = s0 if relative else 0.0
        for sign, kind in ((1, "clue_a"), (-1, "clue_b")):
            for s in k[kind]:
                win.append(sign * (s - z) > 0)
                swing.append(abs(s - s0))
        far += [s - z > 0 for s in k["far_a"]] + [s - z < 0 for s in k["far_b"]]
        last += [s - z < 0 for s in k["seq_ab"]] + [s - z > 0 for s in k["seq_ba"]]
        nswing += [abs(s - s0) for s in k["clue_neutral"]]
        nflip += [abs(s - s0) > NEUTRAL_LIMIT for s in k["clue_neutral"]]
    return {
        "n_triples": len(triples),
        "win_rate": _rate(win),
        "far_win_rate": _rate(far),
        "last_clue_win_rate": _rate(last),
        "neutral_flip_rate": _rate(nflip),
        "mean_swing": _mean(swing),
        "mean_neutral_swing": _mean(nswing),
    }


def recompute(pool: list[dict], results: dict[str, dict]) -> dict:
    want: dict[str, set[str]] = {}
    for row in pool:
        want.setdefault(row["source_run"], set()).add(row["id"])
    out = {}
    for scorer in SCORERS:
        picked, runs_used = [], []
        for run, ids in want.items():
            per = results[run]["per_triple"]
            if scorer not in per:
                continue
            got = [tr for tr in per[scorer] if tr["id"] in ids]
            if len(got) != len(ids):
                raise ValueError(f"{run}/{scorer}: pool ids missing from the run")
            picked += got
            runs_used.append(run)
        out[scorer] = {
            "runs": runs_used,
            "relative": rates(picked, relative=True),
            "raw": rates(picked, relative=False),
        }
    # Like-for-like: the transformer on exactly the triples the clue-aware row covers.
    sub = [
        tr
        for run in out["assoc"]["runs"]
        for tr in results[run]["per_triple"]["transformer"]
        if tr["id"] in want[run]
    ]
    out["transformer_on_assoc_triples"] = {
        "runs": out["assoc"]["runs"],
        "relative": rates(sub, relative=True),
        "raw": rates(sub, relative=False),
    }
    return out


def render(r: dict) -> str:
    def pct(x):
        return "n/a" if x is None else f"{100 * x:.1f}%"

    def num(x):
        return "n/a" if x is None else f"{x:.3f}"

    names = {
        "transformer": "transformer (step 8170)",
        "ngram": "5-gram (pre-registered)",
        "assoc": "clue-aware (supplementary)",
        "transformer_on_assoc_triples": "transformer, same triples as clue-aware",
    }
    lines = [
        "# Relative scoring on the game pool (ADR-023 change 2, post hoc)",
        "",
        f"Pool: `game_pool.jsonl` (`{r['pool_sha256'][:12]}…`, {r['n_pool']} triples). "
        "Recomputed from the stored Phase 8b scores; no model was run. Relative score = "
        "s − s0. **Post hoc:** the pool and this rule were chosen after Phase 8b was scored, "
        "and Phase 8b failed as pre-registered (ADR-022 result).",
        "",
        "| Scorer | triples | win (rel) | win (raw) | far win (rel) | far win (raw) | "
        "last clue wins (rel) | neutral tilt > 2:1 | mean swing | neutral swing |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in ROWS:
        rel, raw = r["scorers"][s]["relative"], r["scorers"][s]["raw"]
        lines.append(
            f"| {names[s]} | {rel['n_triples']} | {pct(rel['win_rate'])} | "
            f"{pct(raw['win_rate'])} | {pct(rel['far_win_rate'])} | {pct(raw['far_win_rate'])} | "
            f"{pct(rel['last_clue_win_rate'])} | {pct(rel['neutral_flip_rate'])} | "
            f"{num(rel['mean_swing'])} | {num(rel['mean_neutral_swing'])} |"
        )
    lines += [
        "",
        "The clue-aware baseline exists only in run 2, so its row covers the run-2 part of "
        "the pool; the row above it is the transformer on the same triples. The 5-gram never sees "
        "a clue: its 4-token context reaches back only past the frame's start, so any prefix "
        "shifts it by the same amount whatever the clue says. A tie (no shift) counts as a loss.",
        "",
        "Neutral tilt: share of neutral clues that move the relative score by more than ln 2 "
        "(odds beyond 2:1).",
        "",
    ]
    return "\n".join(lines)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pool", type=Path, default=REPO / "benchmarks/steering/game_pool.jsonl")
    ap.add_argument("--out", type=Path, default=REPO / "benchmarks/results/relative_scoring.json")
    args = ap.parse_args(argv)
    meta = json.loads(args.pool.with_name(args.pool.stem + "_meta.json").read_text("utf-8"))
    pool_bytes = args.pool.read_bytes()
    sha = hashlib.sha256(pool_bytes).hexdigest()
    if sha != meta["pool_sha256"]:
        raise SystemExit("game pool does not match its meta")
    pool = [json.loads(x) for x in pool_bytes.decode("utf-8").splitlines() if x.strip()]
    results = {r["run"]: json.loads((REPO / r["result"]).read_text("utf-8")) for r in meta["runs"]}
    out = {
        "adr": "ADR-023 change 2 (post hoc)",
        "pool_sha256": sha,
        "n_pool": len(pool),
        "neutral_limit": NEUTRAL_LIMIT,
        "scorers": recompute(pool, results),
    }
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    md = args.out.with_suffix(".md")
    md.write_text(render(out), encoding="utf-8", newline="\n")
    sys.stdout.reconfigure(encoding="utf-8")
    print(render(out))


if __name__ == "__main__":
    main()
