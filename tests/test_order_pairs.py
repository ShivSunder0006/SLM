"""ADR-023 change 3: the word-order pairs are fixed before scoring and well formed."""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PAIRS = REPO / "benchmarks/steering/order_pairs.jsonl"
META = REPO / "benchmarks/steering/order_pairs_meta.json"
POOL = REPO / "benchmarks/steering/game_pool.jsonl"


def _words(text):
    return re.findall(r"[a-z]+", text.lower())


def test_pairs_match_meta_and_pool():
    meta = json.loads(META.read_text("utf-8"))
    assert hashlib.sha256(PAIRS.read_bytes()).hexdigest() == meta["sha256"]
    pool_meta = json.loads((REPO / "benchmarks/steering/game_pool_meta.json").read_text("utf-8"))
    assert meta["game_pool_sha256"] == pool_meta["pool_sha256"]
    pool = {json.loads(x)["id"]: json.loads(x) for x in POOL.read_text("utf-8").splitlines()}
    rows = [json.loads(x) for x in PAIRS.read_text("utf-8").splitlines()]
    assert len(rows) == meta["n_items"] == 40
    assert len({r["id"] for r in rows}) == len({r["pool_id"] for r in rows}) == 40
    for r in rows:
        p = pool[r["pool_id"]]
        assert (r["frame"], r["a"], r["b"]) == (p["frame"], p["a"], p["b"])


def test_each_pair_is_a_swap_with_the_same_words_and_no_leak():
    meta = json.loads(META.read_text("utf-8"))
    for line in PAIRS.read_text("utf-8").splitlines():
        r = json.loads(line)
        ca, cb = r["clue_a"], r["clue_b"]
        assert ca != cb and Counter(_words(ca)) == Counter(_words(cb))
        # clue_b is the template with the two cue words swapped
        tmpl = meta["templates"][r["template"]]
        pat = re.escape(tmpl).replace(r"\{S\}", "(?P<S>.+?)", 1).replace(r"\{S\}", "(?P=S)")
        pat = pat.replace(r"\{X\}", r"(?P<X>\w+)").replace(r"\{Y\}", r"(?P<Y>\w+)")
        ma, mb = re.fullmatch(pat, ca), re.fullmatch(pat, cb)
        assert ma and mb, (ca, cb)
        assert (ma["X"], ma["Y"]) == (mb["Y"], mb["X"]) and ma["S"] == mb["S"]
        for w in (r["a"], r["b"]):
            t = w.lower()
            assert not any(v.startswith(t) or v.endswith(t) for v in _words(ca + " " + cb))
