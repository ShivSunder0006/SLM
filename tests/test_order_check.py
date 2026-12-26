"""ADR-023 change 3: the word-order scorer (metrics, refusals, CLI end to end)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")

REPO = Path(__file__).resolve().parents[1]


def load_cli():
    spec = importlib.util.spec_from_file_location("order_cli", REPO / "scripts/order_check.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["order_cli"] = mod
    spec.loader.exec_module(mod)
    return mod


def item(i, ra, rb, t="A"):
    return {"id": i, "template": t, "s0": 0.0, "rel_a": ra, "rel_b": rb,
            "right_a": ra > 0, "right_b": rb < 0}  # fmt: skip


def test_summary_and_thresholds_handmade():
    cli = load_cli()
    scored = [item("o1", 1.0, -1.0), item("o2", 1.0, 1.0), item("o3", 0.0, 0.0, "B"),
              item("o4", 2.0, -0.5, "B")]  # fmt: skip
    m = cli.summarize(scored)
    assert m["context_rate"] == 5 / 8  # o1 2, o2 1, o3 0 (ties lose), o4 2
    assert m["item_rate"] == 2 / 4
    assert m["by_template"]["B"] == {"n_items": 2, "context_rate": 0.5, "item_rate": 0.5}
    a = cli.acceptance(m)
    assert a["P8c-AC1"] is False and a["P8c-AC2"] is True
    assert cli.THRESHOLDS == {"min_context_rate": 0.70, "min_item_rate": 0.50}


def _write_pairs(tmp_path, rows):
    p = tmp_path / "order_pairs.jsonl"
    text = "".join(json.dumps(r) + "\n" for r in rows)
    p.write_bytes(text.encode("utf-8"))
    meta = {"sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "n_items": len(rows)}
    (tmp_path / "order_pairs_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return p


def test_refuses_edited_pairs_and_leaks(tmp_path):
    cli = load_cli()
    row = {"id": "o1", "frame": "The girl saw the", "a": "box", "b": "door", "template": "A",
           "clue_a": "She wanted the gift, not the knock.",
           "clue_b": "She wanted the knock, not the gift."}  # fmt: skip
    p = _write_pairs(tmp_path, [row])
    assert cli.load_pairs(p)[0] == [row]
    p.write_text(p.read_text() + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="does not match"):
        cli.load_pairs(p)
    leak = dict(row, clue_a="She wanted the boxes, not the knock.")
    with pytest.raises(SystemExit, match="leaks"):
        cli.load_pairs(_write_pairs(tmp_path, [leak]))


def test_refuses_pairs_that_tokenize_differently():
    cli = load_cli()

    class Tok:
        def encode(self, text):
            return type("E", (), {"ids": [len(w) for w in text.split()]})()

    row = {"id": "o1", "frame": "f", "clue_a": "aa b", "clue_b": "b aaa"}
    with pytest.raises(SystemExit, match="tokenize differently"):
        cli.check_same_tokens([row], Tok())
    cli.check_same_tokens([dict(row, clue_b="b aa")], Tok())


def test_cli_end_to_end_tiny(tmp_path, base_cfg_dict):
    from eval_helpers import make_checkpoint, make_eval_data
    from tokenizers import Tokenizer

    from edgelm.data.shards import encode_stories, write_shard
    from edgelm.evaluation.steering import leaks

    data = make_eval_data(tmp_path)
    tok = Tokenizer.from_file(str(data / "tokenizer" / "tokenizer.json"))
    stories = json.loads((data / "stories.json").read_text(encoding="utf-8"))
    write_shard(encode_stories(tok, stories["train"]), data / "train.bin", 400)
    clue = "She wanted the {X}, not the {Y}."
    single = sorted(
        w[1:] for w in tok.get_vocab()
        if w.startswith("\u0120") and w[1:].isalpha() and w[1:].islower() and len(w) > 3
        and len(tok.encode(" " + w[1:], add_special_tokens=False).ids) == 1
    )  # fmt: skip
    a, b = single[0], single[1]
    cues = [w for w in single[2:] if not (leaks(w, a) or leaks(w, b))][:2]
    row = {"id": "o01", "pool_id": "x", "frame": "The girl saw the", "a": a, "b": b,
           "template": "A", "clue_a": clue.format(X=cues[0], Y=cues[1]),
           "clue_b": clue.format(X=cues[1], Y=cues[0])}  # fmt: skip
    pairs = _write_pairs(tmp_path, [row, dict(row, id="o02")])
    ckpt = make_checkpoint(tmp_path / "ckpt", base_cfg_dict)
    out, report = tmp_path / "res" / "order.json", tmp_path / "res" / "order.md"
    cli = load_cli()
    args = ["--ckpt", str(ckpt), "--data-dir", str(data), "--pairs", str(pairs),
            "--out", str(out), "--report", str(report), "--chunk", "500"]  # fmt: skip
    assert cli.main(args) == 0
    r = json.loads(out.read_text(encoding="utf-8"))
    assert r["pairs"]["n_items"] == 2 and r["data"]["splits_read"] == ["train"]
    assert set(r["acceptance"]) >= {"P8c-AC1", "P8c-AC2"}
    # both baselines see the same tokens for clue_a and clue_b: identical relative scores
    for name in ("ngram", "assoc"):
        assert r["baselines"][name]["max_abs_pair_difference"] < 1e-9
    assert "P8c-AC1" in report.read_text(encoding="utf-8")
    out2 = tmp_path / "res" / "order2.json"
    assert cli.main(args[:6] + ["--out", str(out2), "--chunk", "500"]) == 0
    assert json.loads(out2.read_text(encoding="utf-8"))["per_item"] == r["per_item"]
