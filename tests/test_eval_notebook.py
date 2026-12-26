"""Phase 8 Kaggle notebook and prompt file: test-once order, pinned code, data hygiene."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
NB = REPO / "notebooks/kaggle/04_eval.ipynb"
PROMPTS = REPO / "benchmarks/prompts/story_prompts.jsonl"


def _cells() -> list[tuple[str, str]]:
    nb = json.loads(NB.read_text(encoding="utf-8"))
    assert all(not c.get("outputs") for c in nb["cells"])
    return [
        (c["cell_type"], c["source"] if isinstance(c["source"], str) else "".join(c["source"]))
        for c in nb["cells"]
    ]


def test_eval_notebook_code_parses_and_stays_torch_free():
    code = [s for t, s in _cells() if t == "code"]
    for src in code:
        ast.parse(src)
    joined = "\n".join(code)
    assert "import torch\n" not in joined and "from edgelm" not in joined
    for needle in (
        'EDGELM_REF = "1411ce4"',
        "pip install -q -e . --no-deps",
        "scripts/verify_shards.py",
        "scripts/fetch_checkpoint.py",
        "scripts/verify_checkpoint.py",
        'get_secret("HF_TOKEN")',
        'os.environ["CUDA_VISIBLE_DEVICES"] = "0"',
        "EXPECTED_STEP = 8170",
        "eval_results",
    ):
        assert needle in joined, needle


def test_eval_notebook_evaluates_test_exactly_once_before_the_rerun():
    code = [s for t, s in _cells() if t == "code"]
    evaluate_calls = [s for s in code if "scripts/evaluate.py" in s]
    test_cells = [s for s in evaluate_calls if "--split test" in s]
    assert len(test_cells) == 1
    test_cell = test_cells[0]
    assert "--protocols doc,llamacpp" in test_cell and "--gens" in test_cell
    assert "--efficiency" in test_cell and "--access-log" in test_cell
    assert "--force-retest" in test_cell and "if FORCE_RETEST" in test_cell
    rerun = [s for s in evaluate_calls if "--split val" in s]
    assert len(rerun) == 1 and code.index(test_cell) < code.index(rerun[0])
    assert "--compare" in rerun[0]
    scaling = [s for s in evaluate_calls if "--scaling" in s]
    assert len(scaling) == 1 and code.index(rerun[0]) < code.index(scaling[0])
    assert "FORCE_RETEST = False" in "\n".join(code)


def test_no_secrets_in_phase8_files():
    pat = re.compile(r"hf_[A-Za-z0-9]{20,}|WANDB_API_KEY\s*=\s*['\"][0-9a-f]{20,}")
    for rel in ("notebooks/kaggle/04_eval.ipynb", "scripts/evaluate.py"):
        assert not pat.search((REPO / rel).read_text(encoding="utf-8")), rel


def test_prompt_file_shape_and_sources():
    rows = [json.loads(line) for line in PROMPTS.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 50
    assert all(set(r) == {"id", "source", "prompt"} for r in rows)
    assert [r["source"] for r in rows] == ["handwritten"] * 25 + ["val"] * 25
    assert len({r["id"] for r in rows}) == 50
    assert len({" ".join(r["prompt"].lower().split()) for r in rows}) == 50
    report = json.loads(PROMPTS.with_name("story_prompts_report.json").read_text("utf-8"))
    assert [p["id"] for p in report["val_prompts"]] == [r["id"] for r in rows[25:]]
    assert all(
        p["coverage"] < report["data_config"]["contamination_threshold"]
        for p in report["val_prompts"]
    )
    # The recomputed split reproduces the Phase 2 val/test story counts exactly.
    meta = json.loads((REPO / "benchmarks/results/phase2_full_meta.json").read_text("utf-8"))
    assert report["n_val_before_contamination"] == meta["splits"]["val"]["n_docs"]
    assert report["n_test_before_contamination"] == meta["splits"]["test"]["n_docs"]


def test_first_sentence_rule():
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("msp", REPO / "scripts/make_story_prompts.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["msp"] = mod
    spec.loader.exec_module(mod)
    assert mod.first_sentence("Once upon a time, there was a girl. She ran.") == (
        "Once upon a time, there was a girl."
    )
    assert mod.first_sentence("Hi there. More.") is None  # too short
    assert mod.first_sentence('"Look!" said Tom to his mom loudly. Then') is None
    assert mod.first_sentence("Tom ran to the big park with\nhis dog today.") is None
    assert mod.canon("A  B\nc") == "a b c"


def test_steering_notebook_is_cpu_only_pinned_and_never_reads_val_or_test():
    nb = json.loads((REPO / "notebooks/kaggle/05_steering.ipynb").read_text(encoding="utf-8"))
    assert all(not c.get("outputs") for c in nb["cells"])
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for src in code:
        ast.parse(src)
    joined = "\n".join(code)
    assert "import torch\n" not in joined and "from edgelm" not in joined
    assert re.search(r'EDGELM_REF = "[0-9a-f]{7,40}"', joined)
    assert joined.count("scripts/steering_feasibility.py") == 2 and "--device cpu" in joined
    assert 'os.environ["CUDA_VISIBLE_DEVICES"] = ""' in joined
    assert "scripts/evaluate.py" not in joined and "--split" not in joined
    assert "steering_results" in joined and "EXPECTED_STEP = 8170" in joined


def test_order_check_notebook_is_cpu_only_pinned_and_never_reads_val_or_test():
    nb = json.loads((REPO / "notebooks/kaggle/06_order_check.ipynb").read_text(encoding="utf-8"))
    assert all(not c.get("outputs") for c in nb["cells"])
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for src in code:
        ast.parse(src)
    joined = "\n".join(code)
    assert "import torch\n" not in joined and "from edgelm" not in joined
    assert re.search(r'EDGELM_REF = "[0-9a-f]{7,40}"', joined)
    assert joined.count("scripts/order_check.py") == 2 and "--device cpu" in joined
    assert joined.count("--pairs {PAIRS}") == 2
    assert 'os.environ["CUDA_VISIBLE_DEVICES"] = ""' in joined
    assert "scripts/evaluate.py" not in joined and "--split" not in joined
    assert "order_results" in joined and "EXPECTED_STEP = 8170" in joined
