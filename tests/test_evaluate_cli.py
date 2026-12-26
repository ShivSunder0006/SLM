"""Phase 8 ``scripts/evaluate.py`` end to end on CPU: tiny model, tiny real-tokenizer shards."""

from __future__ import annotations

import json
import math

import pytest

torch = pytest.importorskip("torch")

from eval_helpers import CTX, make_checkpoint, make_eval_data, make_prompts  # noqa: E402
from test_generation_eval import load_evaluate  # noqa: E402


@pytest.fixture(scope="module")
def ev():
    return load_evaluate()


@pytest.fixture
def setup(tmp_path, base_cfg_dict):
    data = make_eval_data(tmp_path)
    prompts = make_prompts(data, tmp_path / "prompts.jsonl")
    ckpt = make_checkpoint(tmp_path / "ckpt", base_cfg_dict)
    return tmp_path, data, prompts, ckpt


def cli(tmp, data, prompts, ckpt, out, split="test", extra=()):
    return [
        "--ckpt", str(ckpt), "--data-dir", str(data), "--split", split,
        "--protocols", "doc,llamacpp" if split == "test" else "doc",
        "--gens", "--efficiency", "--prompts", str(prompts),
        "--access-log", str(tmp / "test_access_log.json"),
        "--training-summary", str(tmp / "missing.json"),
        "--out", str(out), "--max-len", str(CTX), "--stride", "32", "--batch-size", "4",
        "--max-new-tokens", "6", "--n-reference", "5", "--n-worst", "3",
        "--eff-iters", "1", "--eff-decode-tokens", "2", "--device", "cpu", *extra,
    ]  # fmt: skip


def test_end_to_end_test_run(ev, setup):
    tmp, data, prompts, ckpt = setup
    out = tmp / "res" / "eval_tiny.json"
    assert ev.main(cli(tmp, data, prompts, ckpt, out)) == 0
    r = json.loads(out.read_text(encoding="utf-8"))
    meta = json.loads((data / "meta.json").read_text())["splits"]
    for split in ("val", "test"):
        doc = r[split]["doc"]
        assert doc["n_docs"] == meta[split]["n_docs"]
        assert doc["n_targets"] == meta[split]["n_tokens"] - meta[split]["n_docs"]  # no BOS
        assert doc["bpb"] == pytest.approx(doc["nll_sum"] / math.log(2) / doc["n_bytes"])
        assert len(r[split]["per_position_loss"]["mean"]) == CTX
        assert len(r[split]["worst_docs"]) == 3 and "text" in r[split]["worst_docs"][0]
    assert r["test"]["llamacpp"]["bos_in_ids"] is True
    assert r["test"]["llamacpp"]["n_scored"] > 0
    assert r["prompts"]["val_prompts_found_in_val"] == 3 and r["prompts"]["prompts_in_test"] == 0
    assert set(r["generations"]["summary"]) >= {"greedy", "sampled_all"}
    assert r["generations"]["val_reference"]["n"] == 5
    gens = json.loads((tmp / "res" / "generations_tiny.json").read_text(encoding="utf-8"))
    assert len(gens["generations"]) == 4 * 6
    assert r["efficiency"]["naive_decode"]["kv_cache"] is False
    assert r["checkpoint"]["sha256"] and r["data"]["meta_sha256"] and r["env"]["torch"]
    log = json.loads((tmp / "test_access_log.json").read_text(encoding="utf-8"))["entries"]
    assert len(log) == 1 and log[0]["status"] == "completed"
    assert log[0]["metrics"]["test_doc_ppl"] == r["test"]["doc"]["ppl"]

    # A second test evaluation of the same checkpoint is refused before any work.
    assert ev.main(cli(tmp, data, prompts, ckpt, tmp / "res" / "eval_again.json")) == 2
    assert not (tmp / "res" / "eval_again.json").exists()
    assert len(json.loads((tmp / "test_access_log.json").read_text())["entries"]) == 1

    # A val rerun reproduces every shared section exactly (P8-AC1 style check).
    out2 = tmp / "res2" / "eval_tiny.json"
    assert ev.main(cli(tmp, data, prompts, ckpt, out2, split="val")) == 0
    report = tmp / "det.json"
    assert ev.main(["--compare", str(out), str(out2), "--out", str(report)]) == 0
    rep = json.loads(report.read_text())
    assert rep["identical"] and "val" in rep["compared_sections"]
    assert "generations" in rep["compared_sections"]


def test_two_test_runs_identical_apart_from_timestamps(ev, setup):
    tmp, data, prompts, ckpt = setup
    a, b = tmp / "a" / "eval_x.json", tmp / "b" / "eval_x.json"
    assert ev.main(cli(tmp, data, prompts, ckpt, a)) == 0
    assert ev.main(cli(tmp, data, prompts, ckpt, b, extra=["--force-retest"])) == 0
    ra, rb = (json.loads(p.read_text(encoding="utf-8")) for p in (a, b))
    sections = ("val", "test", "generations", "prompts", "checkpoint", "settings", "data")
    rep = ev.compare_results(ra, rb, sections)
    assert rep["identical"], rep["differences"]
    log = json.loads((tmp / "test_access_log.json").read_text())["entries"]
    assert [e["forced"] for e in log] == [False, True]


def test_crash_after_test_section_keeps_test_results(ev, setup, monkeypatch, base_cfg_dict):
    """A failure after test scoring (here: in generations) keeps the test numbers and the log."""
    tmp, data, prompts, ckpt = setup
    out = tmp / "res" / "eval_crash.json"

    def boom(*a, **k):
        raise RuntimeError("simulated crash during generations")

    monkeypatch.setattr(ev, "run_generations", boom)
    with pytest.raises(RuntimeError, match="simulated crash"):
        ev.main(cli(tmp, data, prompts, ckpt, out))

    r = json.loads(out.read_text(encoding="utf-8"))
    assert r["status"].startswith("partial")
    assert r["test"]["doc"]["n_targets"] > 0 and r["test"]["llamacpp"]["n_scored"] > 0
    assert "generations" not in r and "efficiency" not in r
    log = json.loads((tmp / "test_access_log.json").read_text(encoding="utf-8"))["entries"]
    assert len(log) == 1 and log[0]["status"] == "completed"
    assert log[0]["metrics"]["test_doc_ppl"] == r["test"]["doc"]["ppl"]
    assert log[0]["metrics"]["test_llamacpp_ppl"] == r["test"]["llamacpp"]["ppl"]

    # Scaling reuses the logged result instead of asking for a second test access.
    s_out = tmp / "res" / "scaling.json"
    args = [
        "--scaling", "--ckpt-list", f"big={ckpt}", "--data-dir", str(data),
        "--access-log", str(tmp / "test_access_log.json"), "--out", str(s_out),
        "--max-len", str(CTX), "--stride", "32", "--batch-size", "4", "--device", "cpu",
    ]  # fmt: skip
    assert ev.main(args) == 0
    point = json.loads(s_out.read_text(encoding="utf-8"))["points"][0]
    assert point["source"].startswith("test_access_log")
    assert len(json.loads((tmp / "test_access_log.json").read_text())["entries"]) == 1


def test_missing_test_txt_refused_before_access_log(ev, setup):
    tmp, data, prompts, ckpt = setup
    (data / "test.txt").unlink()
    assert ev.main(cli(tmp, data, prompts, ckpt, tmp / "r.json")) == 2
    assert not (tmp / "test_access_log.json").exists()


def test_compare_detects_a_difference(ev):
    a = {"val": {"doc": {"ppl": 2.0, "seconds": 1}}, "timestamp_utc": "x"}
    b = {"val": {"doc": {"ppl": 2.1, "seconds": 9}}, "timestamp_utc": "y"}
    rep = ev.compare_results(a, b)
    assert not rep["identical"] and rep["differences"] == ["val.doc.ppl: 2.0 != 2.1"]
    b["val"]["doc"]["ppl"] = 2.0
    assert ev.compare_results(a, b)["identical"]


def test_scaling_reuses_logged_result_and_logs_new_checkpoint(ev, setup, base_cfg_dict):
    tmp, data, prompts, ckpt = setup
    first = tmp / "res" / "eval_big.json"
    assert ev.main(cli(tmp, data, prompts, ckpt, first)) == 0
    small = make_checkpoint(tmp / "ckpt_small", base_cfg_dict, step=5, seed=1)
    out = tmp / "res" / "scaling.json"
    args = [
        "--scaling", "--ckpt-list", f"small={small},big={ckpt}", "--data-dir", str(data),
        "--access-log", str(tmp / "test_access_log.json"), "--out", str(out),
        "--max-len", str(CTX), "--stride", "32", "--batch-size", "4", "--device", "cpu",
        "--note", "proxy checkpoint unavailable",
    ]  # fmt: skip
    assert ev.main(args) == 0
    s = json.loads(out.read_text(encoding="utf-8"))
    by = {p["name"]: p for p in s["points"]}
    assert by["big"]["source"].startswith("test_access_log")
    assert by["big"]["test_ppl"] == json.loads(first.read_text())["test"]["doc"]["ppl"]
    assert by["small"]["source"] == "evaluated"
    assert s["label"] == ev.SCALING_LABEL and s["notes"] == ["proxy checkpoint unavailable"]
    log = json.loads((tmp / "test_access_log.json").read_text())["entries"]
    assert [e["purpose"] for e in log] == ["evaluate", "scaling"]


def test_val_prompt_not_in_val_is_an_error(ev, setup):
    tmp, data, prompts, ckpt = setup
    rows = [json.loads(x) for x in prompts.read_text().splitlines()]
    rows[-1]["prompt"] = "This sentence starts no val story at all."
    prompts.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert ev.main(cli(tmp, data, prompts, ckpt, tmp / "r.json", split="val")) == 2
