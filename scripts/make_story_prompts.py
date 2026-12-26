"""Build ``benchmarks/prompts/story_prompts.jsonl``: 25 handwritten + 25 val first sentences.

    python scripts/make_story_prompts.py --raw-dir data/raw \\
        --out benchmarks/prompts/story_prompts.jsonl

Phase 8 prompt set (roadmap §Phase 8 step 3). The val prompts are the first sentences of val
stories, never test. The val split is recomputed from the raw TinyStories files with the
Phase 2 rules (``edgelm.data``: normalize, min/max length and charset filters, exact dedup,
key-based split, 13-gram contamination drop), so no Kaggle data is needed:

1. Val stories are visited in key order (the order of ``val.bin``). A candidate's first
   sentence must have 6-25 words, no newline, balanced quotes, and must not repeat an earlier
   prompt (case-insensitive).
2. No prompt, handwritten or val, may occur in any test story (lowercased, whitespace
   collapsed, substring match against the test split *before* the contamination drop, a
   superset of the real test split). A handwritten prompt that fails this is an error.
3. The candidate's story must survive the contamination drop (13-gram coverage against train
   below the threshold), so it is really in ``val.bin``.

``scripts/evaluate.py`` re-checks the result against the real shards on Kaggle: every val prompt
must start a val story, and (in the test run) no prompt may occur in a test story.

A provenance report (story keys, coverage, raw sha256, rules) is written next to the prompts.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import yaml

from edgelm.data.clean import is_allowed_charset, iter_stories, normalize_story
from edgelm.data.contamination import compute_coverage
from edgelm.data.download import sha256_file
from edgelm.data.split import assign_split, story_key

N_HANDWRITTEN = 25
N_VAL = 25
N_CANDIDATES = 40  # val candidates checked for contamination; the first 25 that pass are kept
MIN_WORDS, MAX_WORDS = 6, 25

# Written for Phase 8: simple TinyStories-style openings with distinctive details, so they are
# unlikely to occur verbatim in any story (the test-split check below enforces it).
HANDWRITTEN = (
    "Once upon a time, a small turtle named Pip wanted to see the top of the hill.",
    "Mia found a shiny blue key under her bed one morning.",
    "The old dog Rufus could not run fast anymore, but he still loved the park.",
    "It was raining, and Ben and his sister had to stay inside all day.",
    "A little cloud lived high in the sky and wished it could be a rainbow.",
    "Grandma gave Leo a seed and told him to plant it by the window.",
    "On the first day of school, Zoe felt shy and held her mom's hand tight.",
    "Sam the squirrel hid his nuts in a hole, but one day the nuts were gone.",
    "There was a big red truck that did not like to get dirty.",
    "Anna and her friend Kim built a fort out of pillows and blankets.",
    "The moon looked down at the sleepy town and saw one light still on.",
    "A brave little mouse wanted to cross the kitchen while the cat was asleep.",
    "Every night, Tim's toy robot came to life when the lights went off.",
    "Lucy wanted to bake a cake for her dad, but she did not know how.",
    "Deep in the sea, a tiny fish was afraid of the dark water below.",
    "Jack got a new kite for his birthday, and the wind was strong that day.",
    "The farmer had a cow named Daisy who liked to sing in the morning.",
    "Ella saw a sad bird with a hurt wing sitting on the fence.",
    "Two frogs lived in a pond and argued about who could jump the highest.",
    "When the snow fell, Max ran outside to make the biggest snowman ever.",
    "A girl named Rosa lost her favorite red shoe at the beach.",
    "The little train had to climb a very tall mountain to bring toys to the town.",
    "Ollie the owl could not sleep during the day like the other owls.",
    "Mom said they would go to the zoo if Nina cleaned her room first.",
    "One sunny day, a bee and a butterfly met in a field of yellow flowers.",
)

# First sentence: up to the first . ! or ? (plus a closing quote) followed by whitespace or end.
_FIRST_SENTENCE = re.compile(r'^(.*?[.!?]"?)(?=\s|$)', re.S)


def canon(text: str) -> str:
    """Lowercase, whitespace collapsed (the form used for the test-overlap check)."""
    return " ".join(text.lower().split())


def first_sentence(story: str) -> str | None:
    m = _FIRST_SENTENCE.match(story)
    if m is None:
        return None
    s = m.group(1).strip()
    if "\n" in s or s.count('"') % 2:
        return None
    if not MIN_WORDS <= len(s.split()) <= MAX_WORDS:
        return None
    return s


def iter_normalized(raw_dir: Path, files: list[str]) -> Iterator[str]:
    for name in files:
        for raw in iter_stories(raw_dir / name):
            yield normalize_story(raw)


def max_chars_of(raw_dir: Path, cfg: dict) -> int:
    """Pass 1: the Phase 2 max-length cut (quantile of lengths after the min_chars filter)."""
    lengths = np.fromiter(
        (len(t) for t in iter_normalized(raw_dir, cfg["files"]) if len(t) >= cfg["min_chars"]),
        dtype=np.int64,
    )
    return int(np.quantile(lengths, cfg["max_chars_quantile"], method="higher"))


def kept(text: str, cfg: dict, max_chars: int) -> bool:
    return cfg["min_chars"] <= len(text) <= max_chars and is_allowed_charset(text)


def split_eval_stories(raw_dir: Path, cfg: dict, max_chars: int) -> dict[str, list]:
    """Pass 2: filtered, deduped val and test stories as (key, text), sorted by key."""
    seen: set[bytes] = set()
    out: dict[str, list] = {"val": [], "test": []}
    for text in iter_normalized(raw_dir, cfg["files"]):
        if not kept(text, cfg, max_chars):
            continue
        key = story_key(text)
        digest = bytes.fromhex(key)
        if digest in seen:
            continue
        seen.add(digest)
        split = assign_split(key, cfg["val_frac"], cfg["test_frac"])
        if split != "train":
            out[split].append((key, text))
    for v in out.values():
        v.sort()
    return out


def iter_train(raw_dir: Path, cfg: dict, max_chars: int) -> Iterator[str]:
    """Pass 3: train stories (duplicates don't change n-gram coverage, so no dedup)."""
    for text in iter_normalized(raw_dir, cfg["files"]):
        if kept(text, cfg, max_chars):
            if assign_split(story_key(text), cfg["val_frac"], cfg["test_frac"]) == "train":
                yield text


def in_test(prompt: str, test_canon: list[str]) -> bool:
    p = canon(prompt)
    return any(p in t for t in test_canon)


def build(raw_dir: Path, cfg: dict, workers: int, log=print) -> tuple[list[dict], dict]:
    t0 = time.time()
    max_chars = max_chars_of(raw_dir, cfg)
    log(f"max_chars={max_chars} ({time.time() - t0:.0f}s)")
    stories = split_eval_stories(raw_dir, cfg, max_chars)
    log(
        f"val={len(stories['val'])} test={len(stories['test'])} (before contamination drop, "
        f"{time.time() - t0:.0f}s)"
    )
    test_canon = [canon(t) for _, t in stories["test"]]

    bad = [p for p in HANDWRITTEN if in_test(p, test_canon)]
    if bad:
        raise SystemExit(f"handwritten prompts found in test stories, rewrite them: {bad}")
    if len(set(map(canon, HANDWRITTEN))) != N_HANDWRITTEN:
        raise SystemExit("handwritten prompts must be unique")

    used = {canon(p) for p in HANDWRITTEN}
    candidates = []  # (key, text, sentence)
    n_in_test = 0
    for key, text in stories["val"]:
        s = first_sentence(text)
        if s is None or canon(s) in used:
            continue
        if in_test(s, test_canon):
            n_in_test += 1
            continue
        used.add(canon(s))
        candidates.append((key, text, s))
        if len(candidates) == N_CANDIDATES:
            break
    log(f"{len(candidates)} val candidates ({n_in_test} skipped: sentence occurs in test)")

    coverage = compute_coverage(
        [t for _, t, _ in candidates],
        iter_train(raw_dir, cfg, max_chars),
        n=cfg["ngram_n"],
        workers=workers,
    )
    log(f"coverage computed ({time.time() - t0:.0f}s)")
    chosen = [
        (c, float(cov))
        for c, cov in zip(candidates, coverage, strict=True)
        if cov < cfg["contamination_threshold"]
    ][:N_VAL]
    if len(chosen) < N_VAL:
        raise SystemExit(f"only {len(chosen)} val candidates survive the contamination drop")

    prompts = [
        {"id": f"h{i:02d}", "source": "handwritten", "prompt": p}
        for i, p in enumerate(HANDWRITTEN, 1)
    ] + [
        {"id": f"v{i:02d}", "source": "val", "prompt": s}
        for i, ((_, _, s), _) in enumerate(chosen, 1)
    ]
    report = {
        "rules": __doc__.split("\n\n")[2].strip(),
        "raw_sha256": {f: sha256_file(raw_dir / f) for f in cfg["files"]},
        "data_config": {k: cfg[k] for k in sorted(cfg) if k != "files"},
        "max_chars": max_chars,
        "n_val_before_contamination": len(stories["val"]),
        "n_test_before_contamination": len(stories["test"]),
        "n_val_candidates": len(candidates),
        "n_val_sentences_skipped_in_test": n_in_test,
        "val_prompts": [
            {"id": f"v{i:02d}", "story_key": k, "coverage": cov}
            for i, ((k, _, _), cov) in enumerate(chosen, 1)
        ],
        "rejected_contaminated": [
            {"story_key": k, "coverage": float(cov)}
            for (k, _, _), cov in zip(candidates, coverage, strict=True)
            if cov >= cfg["contamination_threshold"]
        ],
    }
    return prompts, report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    p.add_argument("--data-config", type=Path, default=Path("configs/data_tinystories.yaml"))
    p.add_argument("--out", type=Path, default=Path("benchmarks/prompts/story_prompts.jsonl"))
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args(argv)

    cfg = yaml.safe_load(args.data_config.read_text(encoding="utf-8"))
    prompts, report = build(args.raw_dir, cfg, args.workers)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for row in prompts:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    report_path = args.out.with_name(args.out.stem + "_report.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out} ({len(prompts)} prompts) and {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
