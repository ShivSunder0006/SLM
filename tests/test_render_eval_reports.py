"""Phase 8 report rendering from real (tiny) evaluate.py outputs."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from eval_helpers import make_checkpoint, make_eval_data, make_prompts  # noqa: E402
from test_evaluate_cli import cli  # noqa: E402
from test_generation_eval import load_evaluate  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def load_render():
    spec = importlib.util.spec_from_file_location(
        "render_reports", REPO / "scripts/render_eval_reports.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["render_reports"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def outputs(tmp_path_factory, base_cfg_dict_module):
    tmp = tmp_path_factory.mktemp("render")
    ev = load_evaluate()
    data = make_eval_data(tmp)
    prompts = make_prompts(data, tmp / "prompts.jsonl", n_hand=25, n_val=25)
    ckpt = make_checkpoint(tmp / "ckpt", base_cfg_dict_module)
    res = tmp / "res"
    assert ev.main(cli(tmp, data, prompts, ckpt, res / "eval_100m.json")) == 0
    assert ev.main(cli(tmp, data, prompts, ckpt, tmp / "rerun" / "eval_100m.json", "val")) == 0
    assert (
        ev.main(
            [
                "--compare",
                str(res / "eval_100m.json"),
                str(tmp / "rerun/eval_100m.json"),
                "--out",
                str(res / "eval_determinism.json"),
            ]
        )
        == 0
    )
    small = make_checkpoint(tmp / "ckpt_small", base_cfg_dict_module, step=5, seed=1)
    assert ev.main([
        "--scaling", "--ckpt-list", f"pilot={small},100m={ckpt}", "--data-dir", str(data),
        "--access-log", str(tmp / "test_access_log.json"), "--out", str(res / "scaling.json"),
        "--max-len", "64", "--stride", "32", "--batch-size", "4", "--device", "cpu",
        "--note", "The 17.3M proxy checkpoint was not kept.",
    ]) == 0  # fmt: skip
    return tmp, res, prompts


@pytest.fixture(scope="module")
def base_cfg_dict_module():
    import yaml

    return yaml.safe_load((REPO / "configs/edgelm_100m.yaml").read_text(encoding="utf-8"))


def make_tags(sheet: dict) -> dict:
    samples = {}
    for i, s in enumerate(sheet["samples"]):
        tags = [] if s["hit_eos"] else ["no_eos_abrupt_end"]
        if i % 3 == 0:
            tags.append("grammar_error")
        if i % 7 == 0:
            tags.append("repetition_loop")
        samples[s["id"]] = {"tags": tags, "note": f"note {i}"}
    return {"tagger": "test", "samples": samples, "worst_docs_notes": "short stories dominate."}


def render_args(tmp: Path, res: Path, prompts: Path, tags: Path) -> list[str]:
    return [
        "render", "--eval", str(res / "eval_100m.json"),
        "--gens", str(res / "generations_100m.json"), "--scaling", str(res / "scaling.json"),
        "--determinism", str(res / "eval_determinism.json"),
        "--access-log", str(tmp / "test_access_log.json"), "--tags", str(tags),
        "--prompts", str(prompts), "--docs-dir", str(tmp / "docs"),
        "--error-dir", str(tmp / "err"), "--scaling-dir", str(tmp / "scaling"),
    ]  # fmt: skip


def test_tag_sheet_and_render(outputs):
    rr = load_render()
    tmp, res, prompts = outputs
    sheet_path = tmp / "sheet.json"
    assert (
        rr.main(
            [
                "tag-sheet",
                "--gens",
                str(res / "generations_100m.json"),
                "--prompts",
                str(prompts),
                "--out",
                str(sheet_path),
            ]
        )
        == 0
    )
    sheet = json.loads(sheet_path.read_text(encoding="utf-8"))
    ids = [s["id"] for s in sheet["samples"]]
    assert len(ids) == 60 and len(set(ids)) == 60
    assert ids[:50] == [
        f"{p}/s0"
        for p in [*(f"h{i:02d}" for i in range(1, 26)), *(f"v{i:02d}" for i in range(1, 26))]
    ]
    assert ids[50:] == [f"h{i:02d}/s1" for i in range(1, 11)]
    tags = tmp / "tags.json"
    tags.write_text(json.dumps(make_tags(sheet)), encoding="utf-8")
    assert rr.main(render_args(tmp, res, prompts, tags)) == 0

    ev = json.loads((res / "eval_100m.json").read_text(encoding="utf-8"))
    report = (tmp / "docs/evaluation_report.md").read_text(encoding="utf-8")
    assert f"{ev['test']['doc']['ppl']:,.4f}" in report
    assert f"{ev['test']['llamacpp']['ppl']:,.4f}" in report
    assert "not representative" in report and "exactly" in report
    assert "1 logged evaluation(s)" in report
    err = (tmp / "docs/error_analysis.md").read_text(encoding="utf-8")
    assert "| `grammar_error` |" in err and "per_position_loss.png" in err
    assert "No sample was tagged with this category." in err  # e.g. prompt_ignored
    assert "short stories dominate." in err
    sc = (tmp / "scaling/scaling_report.md").read_text(encoding="utf-8")
    assert "different token budgets: confounded" in sc and "17.3M proxy" in sc
    for png in ("err/per_position_loss.png", "scaling/scaling.png"):
        assert (tmp / png).stat().st_size > 0
    for text in (report, err, sc):
        assert "[TO MEASURE]" not in text


def test_render_rejects_bad_tags(outputs):
    rr = load_render()
    tmp, res, prompts = outputs
    sheet_path = tmp / "sheet2.json"
    rr.main(
        [
            "tag-sheet",
            "--gens",
            str(res / "generations_100m.json"),
            "--prompts",
            str(prompts),
            "--out",
            str(sheet_path),
        ]
    )
    good = make_tags(json.loads(sheet_path.read_text(encoding="utf-8")))
    tags = tmp / "bad_tags.json"

    missing = json.loads(json.dumps(good))
    missing["samples"].pop(next(iter(missing["samples"])))
    tags.write_text(json.dumps(missing))
    with pytest.raises(SystemExit, match="exactly the 60"):
        rr.main(render_args(tmp, res, prompts, tags))

    unknown = json.loads(json.dumps(good))
    next(iter(unknown["samples"].values()))["tags"] = ["typo"]
    tags.write_text(json.dumps(unknown))
    with pytest.raises(SystemExit, match="unknown tags"):
        rr.main(render_args(tmp, res, prompts, tags))

    no_eos = [s["id"] for s in json.loads(sheet_path.read_text())["samples"] if not s["hit_eos"]]
    if no_eos:  # the tiny model rarely emits EOS in 6 tokens, so there is normally one
        dropped = json.loads(json.dumps(good))
        dropped["samples"][no_eos[0]]["tags"] = []
        tags.write_text(json.dumps(dropped))
        with pytest.raises(SystemExit, match="no_eos_abrupt_end"):
            rr.main(render_args(tmp, res, prompts, tags))
