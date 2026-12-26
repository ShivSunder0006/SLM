"""Phase 8b gameplay feasibility: does a clue steer the next word? (ADR-022, roadmap Phase 8b).

A triple is a frame sentence ending just before a word, two single-token targets ``a`` and ``b``,
and clue sentences for each side. A context is ``[BOS] clue ... frame``; its **score** is
``log P(a) - log P(b)`` at the frame's last position (nats). The sign is the winner.

Contexts per triple (22): no clue; each of the 9 clues alone; each a/b clue followed by the two
filler sentences (long range); and the two-clue sequences ``a_i b_i`` and ``b_i a_i``.

Metrics (thresholds fixed by ADR-022 before any scoring):
- AC1 balance: triples with ``|score(no clue)| <= ln 4``; at least 60 must be balanced.
- AC2 on balanced triples: at least 80% of a/b clues move the score toward their target and at
  least 50% make it the winner.
- AC3 recency: the last clue wins in at most 80% of two-clue sequences (balanced triples).
- AC4 long range: with the fillers, the transformer's steer-to-win rate beats the n-gram's by at
  least 15 points, both measured on the transformer's balanced triples.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence

import numpy as np
import torch

BALANCE_LIMIT = math.log(4.0)
THRESHOLDS = {
    "min_balanced": 60,
    "min_move_rate": 0.80,
    "min_win_rate": 0.50,
    "max_last_clue_win_rate": 0.80,
    "min_long_range_advantage": 0.15,
}
KINDS = ("none", "clue_a", "clue_b", "clue_neutral", "far_a", "far_b", "seq_ab", "seq_ba")

Scorer = Callable[[Sequence[Sequence[int]], Sequence[tuple[int, int]]], np.ndarray]


# --------------------------------------------------------------------------- frames


def words(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


def leaks(text: str, target: str) -> bool:
    """True if ``text`` has ``target`` as a word, an inflection or a compound part at either end.

    Strict on purpose (``doorbell`` leaks ``door``, ``hazelnut`` leaks ``nut``); a false alarm
    only means a clue has to be reworded.
    """
    t = target.lower()
    return any(w.startswith(t) or w.endswith(t) for w in words(text))


def target_id(tok, word: str) -> int:
    """The single token id of ``" " + word``; an error if the word is not one token."""
    ids = tok.encode(" " + word, add_special_tokens=False).ids
    if len(ids) != 1:
        raise ValueError(f"target {word!r} is {len(ids)} tokens, not 1")
    return ids[0]


def validate_triples(rows: Sequence[dict]) -> None:
    """Field, uniqueness and leakage checks (no tokenizer needed)."""
    keys = {"id", "frame", "a", "b", "clues_a", "clues_b", "clues_neutral", "filler"}
    ids = [r.get("id") for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("triple ids must be unique")
    for r in rows:
        if set(r) != keys:
            raise ValueError(f"{r.get('id')}: fields must be exactly {sorted(keys)}")
        if r["a"] == r["b"]:
            raise ValueError(f"{r['id']}: the two targets are the same")
        for name, n in (("clues_a", 3), ("clues_b", 3), ("clues_neutral", 3), ("filler", 2)):
            if len(r[name]) != n:
                raise ValueError(f"{r['id']}: {name} needs {n} sentences")
        for text in [r["frame"], *r["clues_a"], *r["clues_b"], *r["clues_neutral"], *r["filler"]]:
            for t in (r["a"], r["b"]):
                if leaks(text, t):
                    raise ValueError(f"{r['id']}: {text!r} contains target {t!r}")


def contexts_for(r: dict) -> list[tuple[str, int, str]]:
    """``(kind, index, text)`` for the 22 contexts of one triple."""
    f = r["frame"]
    fill = " ".join(r["filler"])
    out = [("none", 0, f)]
    for kind, key in (
        ("clue_a", "clues_a"),
        ("clue_b", "clues_b"),
        ("clue_neutral", "clues_neutral"),
    ):
        out += [(kind, i, f"{c} {f}") for i, c in enumerate(r[key])]
    out += [("far_a", i, f"{c} {fill} {f}") for i, c in enumerate(r["clues_a"])]
    out += [("far_b", i, f"{c} {fill} {f}") for i, c in enumerate(r["clues_b"])]
    pairs = list(zip(r["clues_a"], r["clues_b"], strict=True))
    out += [("seq_ab", i, f"{a} {b} {f}") for i, (a, b) in enumerate(pairs)]
    out += [("seq_ba", i, f"{b} {a} {f}") for i, (a, b) in enumerate(pairs)]
    return out


# --------------------------------------------------------------------------- transformer scorer


class TransformerScorer:
    """Next-token log-probabilities of two targets at each context's last position (FP32)."""

    def __init__(self, model: torch.nn.Module, device="cpu", batch_size: int = 32, pad_id: int = 2):
        self.model, self.device = model.eval(), torch.device(device)
        self.batch_size, self.pad_id = batch_size, pad_id

    @torch.no_grad()
    def __call__(
        self, contexts: Sequence[Sequence[int]], targets: Sequence[tuple[int, int]]
    ) -> np.ndarray:
        out = np.zeros((len(contexts), 2), dtype=np.float64)
        for i0 in range(0, len(contexts), self.batch_size):
            batch = contexts[i0 : i0 + self.batch_size]
            width = max(len(c) for c in batch)
            x = torch.full((len(batch), width), self.pad_id, dtype=torch.long)
            for r, c in enumerate(batch):  # right padding: causal attention never sees it
                x[r, : len(c)] = torch.tensor(c, dtype=torch.long)
            logits, _ = self.model(x.to(self.device))
            last = torch.tensor([len(c) - 1 for c in batch], device=self.device)
            lp = torch.log_softmax(logits[torch.arange(len(batch)), last].float(), dim=-1)
            tg = torch.tensor(targets[i0 : i0 + self.batch_size], device=self.device)
            out[i0 : i0 + len(batch)] = lp.gather(1, tg).double().cpu().numpy()
        return out


# --------------------------------------------------------------------------- scoring and metrics


def score_triples(rows: Sequence[dict], tok, scorer: Scorer) -> list[dict]:
    """Scores of every context of every triple: ``[{id, a, b, contexts: [{kind, i, score}]}]``."""
    flat, owners = [], []
    for t, r in enumerate(rows):
        ta, tb = target_id(tok, r["a"]), target_id(tok, r["b"])
        for kind, i, text in contexts_for(r):
            flat.append((tok.encode(text).ids, (ta, tb)))  # BOS from the post-processor
            owners.append((t, kind, i))
    lp = scorer([c for c, _ in flat], [g for _, g in flat])
    res = [{"id": r["id"], "a": r["a"], "b": r["b"], "contexts": []} for r in rows]
    for (t, kind, i), (la, lb) in zip(owners, lp, strict=True):
        res[t]["contexts"].append({"kind": kind, "i": i, "score": float(la - lb)})
    return res


def _by_kind(tr: dict) -> dict[str, list[float]]:
    d: dict[str, list[float]] = {k: [] for k in KINDS}
    for c in tr["contexts"]:
        d[c["kind"]].append(c["score"])
    return d


def _rate(xs: list[bool]) -> float | None:
    return float(np.mean(xs)) if xs else None


def metrics(scored: Sequence[dict], balanced_ids: set[str] | None = None) -> dict:
    """Balance, steerability, swing, recency and long-range rates (see the module docstring)."""
    base = {tr["id"]: _by_kind(tr)["none"][0] for tr in scored}
    own_balanced = {i for i, s in base.items() if abs(s) <= BALANCE_LIMIT}
    use = own_balanced if balanced_ids is None else balanced_ids
    move, win, far_win, last_win, swing, neutral_swing = [], [], [], [], [], []
    for tr in scored:
        if tr["id"] not in use:
            continue
        k, s0 = _by_kind(tr), base[tr["id"]]
        for sign, kind in ((1, "clue_a"), (-1, "clue_b")):
            for s in k[kind]:
                move.append(sign * (s - s0) > 0)
                win.append(sign * s > 0)
                swing.append(abs(s - s0))
        far_win += [s > 0 for s in k["far_a"]] + [s < 0 for s in k["far_b"]]
        last_win += [s < 0 for s in k["seq_ab"]] + [s > 0 for s in k["seq_ba"]]
        neutral_swing += [abs(s - s0) for s in k["clue_neutral"]]
    return {
        "n_triples": len(scored),
        "n_balanced": len(own_balanced),
        "evaluated_on": "own balanced triples" if balanced_ids is None else "given triple set",
        "n_evaluated": len(use),
        "move_rate": _rate(move),
        "win_rate": _rate(win),
        "far_win_rate": _rate(far_win),
        "last_clue_win_rate": _rate(last_win),
        "mean_swing": float(np.mean(swing)) if swing else None,
        "mean_neutral_swing": float(np.mean(neutral_swing)) if neutral_swing else None,
    }


def acceptance(model_m: dict, ngram_m: dict) -> dict:
    """P8b-AC1..4 from the transformer metrics and the n-gram metrics on the same triples."""
    th = THRESHOLDS
    adv = (
        model_m["far_win_rate"] - ngram_m["far_win_rate"]
        if model_m["far_win_rate"] is not None and ngram_m["far_win_rate"] is not None
        else None
    )

    def ok(x, cond):
        return x is not None and cond(x)

    return {
        "P8b-AC1": ok(model_m["n_balanced"], lambda x: x >= th["min_balanced"]),
        "P8b-AC2": ok(model_m["move_rate"], lambda x: x >= th["min_move_rate"])
        and ok(model_m["win_rate"], lambda x: x >= th["min_win_rate"]),
        "P8b-AC3": ok(model_m["last_clue_win_rate"], lambda x: x <= th["max_last_clue_win_rate"]),
        "P8b-AC4": ok(adv, lambda x: x >= th["min_long_range_advantage"]),
        "long_range_advantage": adv,
        "thresholds": th,
    }


def balance_ranking(scored: Sequence[dict], k: int = 10) -> dict:
    """The ``k`` most and least balanced triples by ``|score(no clue)|``."""
    rows = sorted(
        (
            {"id": tr["id"], "a": tr["a"], "b": tr["b"], "score": _by_kind(tr)["none"][0]}
            for tr in scored
        ),
        key=lambda x: (abs(x["score"]), x["id"]),
    )
    return {"most_balanced": rows[:k], "least_balanced": rows[::-1][:k]}
