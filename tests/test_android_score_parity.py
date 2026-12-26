"""P10-AC8 comparison logic (scripts/android_score_parity.py) on synthetic scores."""

import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("asp", REPO / "scripts" / "android_score_parity.py")
asp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(asp)


def rows(scores):
    """One triple: no-clue context first, then clue contexts."""
    out = [{"id": "t1", "kind": "none", "i": 0, "context": "f", "score": scores[0]}]
    out += [{"id": "t1", "kind": "clue_a", "i": i, "context": f"c{i} f", "score": s}
            for i, s in enumerate(scores[1:])]  # fmt: skip
    return out


def test_signs_use_relative_scores():
    # Raw scores all positive, but relative to s0 = 1.0 the second clue loses on both sides.
    desk = rows([1.0, 2.0, 0.5, 1.5])
    phone = rows([1.001, 2.001, 0.501, 1.499])
    r = asp.compare(phone, desk)
    assert r["n_clue_contexts"] == 3 and r["winner_agreement"] == 1.0 and r["pass"]
    assert r["max_abs_delta_log_odds"] == pytest.approx(0.001)


def test_a_flip_is_counted_and_listed():
    desk = rows([0.0, 0.01, -3.0, 2.0])
    phone = rows([0.0, -0.01, -3.0, 2.0])
    r = asp.compare(phone, desk)
    assert r["n_disagree"] == 1 and not r["pass"]
    assert r["disagreements"][0]["i"] == 0


def test_exact_zero_is_a_draw_and_must_match():
    r = asp.compare(rows([1.0, 1.0]), rows([1.0, 1.0 + 1e-9]))
    assert r["n_disagree"] == 1


def test_mismatched_or_nan_inputs_are_errors():
    with pytest.raises(ValueError, match="differ"):
        asp.compare(rows([0.0, 1.0]), rows([0.0, 1.0, 2.0]))
    with pytest.raises(ValueError, match="NaN"):
        asp.compare(rows([0.0, None]), rows([0.0, 1.0]))
    bad = rows([0.0, 1.0])
    bad[1]["context"] = "other"
    with pytest.raises(ValueError, match="text differs"):
        asp.compare(bad, rows([0.0, 1.0]))


def test_export_matches_phase8b_context_count():
    pytest.importorskip("torch")  # steering.py imports torch
    ctx = asp.build_contexts(asp.load_jsonl(asp.POOL))
    assert len(ctx) == 87 * 22 == 1914
    assert sum(r["kind"] != "none" for r in ctx) == 1827
