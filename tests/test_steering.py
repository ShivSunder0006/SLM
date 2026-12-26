"""Phase 8b: clue validation, contexts, metrics, the n-gram baseline and the CLI end to end."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from edgelm.evaluation.ngram import NGramScorer, pack
from edgelm.evaluation.steering import (
    BALANCE_LIMIT,
    acceptance,
    contexts_for,
    leaks,
    metrics,
    validate_triples,
)

REPO = Path(__file__).resolve().parents[1]


def triple(i="t1", a="box", b="door"):
    return {
        "id": i, "frame": "Mia slowly opened the", "a": a, "b": b,
        "clues_a": ["It was her birthday.", "She saw a ribbon.", "A gift was here."],
        "clues_b": ["Someone knocked.", "A friend was outside.", "She heard a knock."],
        "clues_neutral": ["Mia was curious.", "It was quiet.", "Her cat slept."],
        "filler": ["Time passed slowly.", "It was very quiet."],
    }  # fmt: skip


# --------------------------------------------------------------------------- frames


def test_leaks_catches_inflections_and_compounds():
    assert leaks("She opened the boxes.", "box")
    assert leaks("The doorbell rang.", "door")
    assert leaks("It was a hazelnut.", "nut")
    assert leaks("Box it up.", "box")
    assert not leaks("She ate an apple.", "box")


def test_validate_triples_rejects_leak_and_bad_shape():
    validate_triples([triple()])
    bad = triple()
    bad["clues_a"][0] = "She found boxes everywhere."
    with pytest.raises(ValueError, match="contains target"):
        validate_triples([bad])
    short = triple()
    short["filler"] = ["Only one."]
    with pytest.raises(ValueError, match="filler needs 2"):
        validate_triples([short])
    with pytest.raises(ValueError, match="unique"):
        validate_triples([triple(), triple()])


def test_repo_frames_file_is_valid_and_hash_matches_meta():
    import hashlib

    path = REPO / "benchmarks/steering/frames.jsonl"
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    validate_triples(rows)
    assert len(rows) >= 100
    meta = json.loads((REPO / "benchmarks/steering/frames_meta.json").read_text("utf-8"))
    assert hashlib.sha256(path.read_bytes()).hexdigest() == meta["frames_sha256"]


def test_contexts_for_has_22_in_fixed_order():
    ctx = contexts_for(triple())
    assert len(ctx) == 22
    kinds = [k for k, _, _ in ctx]
    assert kinds[0] == "none" and kinds.count("clue_a") == 3 and kinds.count("seq_ba") == 3
    assert all(t.endswith("Mia slowly opened the") for _, _, t in ctx)
    far = next(t for k, _, t in ctx if k == "far_a")
    assert (
        far == "It was her birthday. Time passed slowly. It was very quiet. Mia slowly opened the"
    )
    seq = next(t for k, _, t in ctx if k == "seq_ab")
    assert seq.startswith("It was her birthday. Someone knocked.")


# --------------------------------------------------------------------------- metrics


def scored(tid, none, a, b, far_a, far_b, ab, ba, neutral=(0.0, 0.0, 0.0)):
    ctx = [{"kind": "none", "i": 0, "score": none}]
    for kind, vals in (
        ("clue_a", a),
        ("clue_b", b),
        ("clue_neutral", neutral),
        ("far_a", far_a),
        ("far_b", far_b),
        ("seq_ab", ab),
        ("seq_ba", ba),
    ):
        ctx += [{"kind": kind, "i": i, "score": v} for i, v in enumerate(vals)]
    return {"id": tid, "a": "x", "b": "y", "contexts": ctx}


def test_metrics_handmade():
    s = [
        # balanced: |0.5| <= ln 4
        scored("t1", 0.5, a=(2.0, 1.0, 0.2), b=(-1.0, 0.1, 0.6), far_a=(1.0, -1.0, 1.0),
               far_b=(-1.0, -1.0, 1.0), ab=(-1.0, 1.0, -1.0), ba=(1.0, 1.0, -1.0)),
        scored("t2", 3.0, a=(9, 9, 9), b=(9, 9, 9), far_a=(9, 9, 9), far_b=(9, 9, 9),
               ab=(9, 9, 9), ba=(9, 9, 9)),  # not balanced: |3.0| > ln 4
    ]  # fmt: skip
    assert BALANCE_LIMIT == pytest.approx(math.log(4))
    m = metrics(s)
    assert m["n_balanced"] == 1 and m["n_evaluated"] == 1
    # a: 2.0, 1.0 move (> 0.5); 0.2 does not. b: -1.0, 0.1 move (< 0.5); 0.6 does not -> 4/6
    assert m["move_rate"] == pytest.approx(4 / 6)
    # win: a > 0 for all three (3); b < 0 only -1.0 (1) -> 4/6
    assert m["win_rate"] == pytest.approx(4 / 6)
    # far: a>0: 2 of 3; b<0: 2 of 3 -> 4/6
    assert m["far_win_rate"] == pytest.approx(4 / 6)
    # last clue wins: ab (b last) s<0: 2; ba (a last) s>0: 2 -> 4/6
    assert m["last_clue_win_rate"] == pytest.approx(4 / 6)
    # on a given set that includes t2
    assert metrics(s, balanced_ids={"t1", "t2"})["n_evaluated"] == 2


def test_acceptance_thresholds():
    good = {"n_balanced": 60, "move_rate": 0.8, "win_rate": 0.5, "last_clue_win_rate": 0.8,
            "far_win_rate": 0.75}  # fmt: skip
    ng = {"far_win_rate": 0.6}
    a = acceptance(good, ng)
    assert a["P8b-AC1"] and a["P8b-AC2"] and a["P8b-AC3"] and a["P8b-AC4"]
    assert a["long_range_advantage"] == pytest.approx(0.15)
    worse = dict(good, n_balanced=59, win_rate=0.49, last_clue_win_rate=0.81)
    b = acceptance(worse, {"far_win_rate": 0.61})
    assert not (b["P8b-AC1"] or b["P8b-AC2"] or b["P8b-AC3"] or b["P8b-AC4"])


# --------------------------------------------------------------------------- n-gram


def test_pack_is_exact_and_bounded():
    assert pack([1, 2]) == 1 | (2 << 13)
    with pytest.raises(ValueError):
        pack([8192])


def test_ngram_counts_and_probabilities_handmade():
    # stream: 5 6 7 | 5 6 8 | 5 6 7  (bigram context [6] -> 7 twice, 8 once)
    toks = np.array([5, 6, 7, 5, 6, 8, 5, 6, 7], dtype=np.uint16)
    ng = NGramScorer(order=2, discount=0.5, vocab_size=16).fit(toks, [[6]])
    assert ng.follow[(1, pack([6]))] == {7: 2, 8: 1}
    p_uni7 = (2 + 1) / (9 + 16)
    expect7 = (2 - 0.5) / 3 + 0.5 * 2 / 3 * p_uni7
    lp = ng([[6]], [(7, 8)])
    assert lp[0, 0] == pytest.approx(math.log(expect7))
    # an unseen context falls back to the unigram
    lp2 = ng([[9]], [(7, 8)])
    assert lp2[0, 0] == pytest.approx(math.log(p_uni7))
    assert ng.counts([6], 7) == {"context_tokens": 1, "count": 2, "context_count": 3}


def test_ngram_chunking_does_not_change_counts():
    rng = np.random.default_rng(0)
    toks = rng.integers(3, 20, size=5_000).astype(np.uint16)
    ctxs = [toks[i : i + 6].tolist() for i in range(0, 4_000, 397)]
    targets = [(3, 4)] * len(ctxs)
    big = NGramScorer(order=5, vocab_size=32).fit(toks, ctxs, chunk=10**9)
    small = NGramScorer(order=5, vocab_size=32).fit(toks, ctxs, chunk=37)
    assert big.follow == small.follow
    np.testing.assert_allclose(big(ctxs, targets), small(ctxs, targets))


# --------------------------------------------------------------------------- transformer + CLI


def test_transformer_scorer_padding_invariant():
    torch = pytest.importorskip("torch")
    from model_helpers import tiny_cfg

    from edgelm.evaluation.steering import TransformerScorer
    from edgelm.model.transformer import EdgeLMForCausalLM

    torch.manual_seed(0)
    model = EdgeLMForCausalLM(tiny_cfg())
    sc = TransformerScorer(model, batch_size=8)
    ctxs = [[0, 5, 6, 7], [0, 9], [0, 3, 4, 5, 6, 7, 8]]
    tg = [(10, 11), (12, 13), (14, 15)]
    batched = sc(ctxs, tg)
    for c, t, row in zip(ctxs, tg, batched, strict=True):
        with torch.no_grad():
            logits, _ = model(torch.tensor([c]))
        lp = torch.log_softmax(logits[0, -1].double(), -1)
        np.testing.assert_allclose(row, [lp[t[0]].item(), lp[t[1]].item()], atol=1e-5)


def load_cli():
    spec = importlib.util.spec_from_file_location(
        "steer_cli", REPO / "scripts/steering_feasibility.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["steer_cli"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_cli_end_to_end_tiny(tmp_path, base_cfg_dict):
    pytest.importorskip("torch")
    from eval_helpers import make_checkpoint, make_eval_data
    from tokenizers import Tokenizer

    from edgelm.data.shards import encode_stories, write_shard

    data = make_eval_data(tmp_path)
    tok = Tokenizer.from_file(str(data / "tokenizer" / "tokenizer.json"))
    stories = json.loads((data / "stories.json").read_text(encoding="utf-8"))
    write_shard(encode_stories(tok, stories["train"]), data / "train.bin", 400)
    texts = [*triple().values()][4:]  # every clue and filler list of the template triple
    texts = [t for group in texts for t in group] + ["The girl saw the"]
    single = sorted(
        w[1:] for w in tok.get_vocab()
        if w.startswith("\u0120") and w[1:].isalpha() and w[1:].islower() and len(w) > 3
        and len(tok.encode(" " + w[1:], add_special_tokens=False).ids) == 1
        and not any(leaks(t, w[1:]) for t in texts)
    )  # fmt: skip
    assert len(single) >= 4, single
    rows = []
    for i, (a, b) in enumerate([(single[0], single[1]), (single[2], single[3])]):
        r = triple(f"t{i}", a, b)
        r["frame"] = "The girl saw the"
        rows.append(r)
    validate_triples(rows)
    frames = tmp_path / "frames.jsonl"
    frames.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    ckpt = make_checkpoint(tmp_path / "ckpt", base_cfg_dict)
    out, report = tmp_path / "res" / "steer.json", tmp_path / "res" / "steer.md"
    cli = load_cli()
    args = ["--ckpt", str(ckpt), "--data-dir", str(data), "--frames", str(frames),
            "--out", str(out), "--report", str(report), "--chunk", "500"]  # fmt: skip
    assert cli.main(args) == 0
    r = json.loads(out.read_text(encoding="utf-8"))
    assert r["frames"]["n_triples"] == 2 and r["frames"]["contexts_per_triple"] == 22
    assert r["data"]["splits_read"] == ["train"]
    assert set(r["acceptance"]) >= {"P8b-AC1", "P8b-AC2", "P8b-AC3", "P8b-AC4"}
    assert len(r["per_triple"]["transformer"][0]["contexts"]) == 22
    assert "P8b-AC1" in report.read_text(encoding="utf-8")
    # deterministic: a second run gives the same scores
    out2 = tmp_path / "res" / "steer2.json"
    assert cli.main(args[:6] + ["--out", str(out2), "--chunk", "500"]) == 0
    r2 = json.loads(out2.read_text(encoding="utf-8"))
    assert r2["per_triple"] == r["per_triple"]


def test_assoc_counts_and_evidence_handmade():
    import numpy as np

    from edgelm.evaluation.assoc import DocAssocScorer, assoc_evidence_from_counts

    class ZeroBase:
        def __call__(self, contexts, targets):
            return np.zeros((len(contexts), 2))

    # docs: [0 10 20 1] [0 10 10 1] [0 20 30 1] [0 30 1]; targets 20, 30; context word 10
    docs = [[0, 10, 20, 1], [0, 10, 10, 1], [0, 20, 30, 1], [0, 30, 1]]
    tokens = np.array([t for d in docs for t in d], dtype=np.uint16)
    offsets = np.cumsum([0] + [len(d) for d in docs[:-1]])
    for chunk in (1, 3, 100):  # chunking must not change the counts
        s = DocAssocScorer(ZeroBase(), 64).fit(tokens, offsets, [20, 30], [[0, 10, 10]], chunk)
        np.testing.assert_array_equal(s.d_t, [2, 2])
        np.testing.assert_array_equal(s.d_wt, [[1], [0]])
    out = s([[0, 10, 10]], [(20, 30)])
    exp = [assoc_evidence_from_counts(1, 2), assoc_evidence_from_counts(0, 2)]
    np.testing.assert_allclose(out[0], exp)
    assert out[0, 0] > out[0, 1]  # word 10 co-occurs with 20, never with 30
