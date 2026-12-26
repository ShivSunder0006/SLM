"""Phase 9 Part A end to end on a random tiny model (@llamacpp; needs built binaries).

Runs in edgelm-dev after ``scripts/build_llamacpp.sh`` (ADR-024). Environment:
EDGELM_CONVERTER_PY (default /opt/llamaconv/bin/python, the converter venv) and
EDGELM_TOKENIZER_DIR (default data/full/tokenizer, else data/dev01_b/tokenizer).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.llamacpp
torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

REPO = Path(__file__).resolve().parents[1]
BIN = REPO / "build/llamacpp/bin"
CONV_PY = Path(os.environ.get("EDGELM_CONVERTER_PY", "/opt/llamaconv/bin/python"))
STRESS = [
    "Once upon a time, there was a girl.",
    "It's 3 o'clock.  Two  spaces\nand a newline.",
    "Numbers: 12345 and 3.14!",
    'Tom said, "I\'m here."\n\nThe end.',
    " leading space",
    "tabs\tand\t\ttabs",
]


def _tok_dir() -> Path:
    for d in (
        os.environ.get("EDGELM_TOKENIZER_DIR"),
        "data/full/tokenizer",
        "data/dev01_b/tokenizer",
    ):
        if d and (REPO / d / "tokenizer.json").is_file():
            return REPO / d
    pytest.skip("no tokenizer directory")


@pytest.fixture(scope="module")
def tiny_gguf(tmp_path_factory):
    if not (BIN / "edgelm-logits").exists() or not CONV_PY.exists():
        pytest.skip("llama.cpp binaries or converter venv not built")
    from edgelm.export.to_hf import export_hf

    sys.path.insert(0, str(REPO / "scripts"))
    import make_random_checkpoint

    tmp = tmp_path_factory.mktemp("parta")
    ckpt = make_random_checkpoint.make("tiny", tmp / "ckpt")
    tok = _tok_dir()
    hf = export_hf(ckpt, tok, tmp / "hf")
    conv = [str(CONV_PY), str(REPO / "scripts/convert_with_edgelm_pretok.py")]
    h = subprocess.run([*conv, "--print-hash", str(hf)], check=True, capture_output=True, text=True)
    pretok_hash = h.stdout.strip().splitlines()[-1]
    gguf = tmp / "tiny-f16.gguf"
    subprocess.run(
        [*conv, str(hf), "--outtype", "f16", "--outfile", str(gguf), "--pretok-hash", pretok_hash],
        check=True,
        capture_output=True,
    )
    return {"ckpt": ckpt, "tok": tok, "gguf": gguf, "tmp": tmp}


def test_gguf_metadata(tiny_gguf):
    from edgelm.export.gguf_checks import assert_metadata
    from edgelm.utils.config import load_config

    cfg = load_config(tiny_gguf["ckpt"] / "config.yaml").model
    assert_metadata(tiny_gguf["gguf"], cfg)


def test_tokenizer_parity_stress(tiny_gguf):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tiny_gguf["tok"] / "tokenizer.json"))
    for text in STRESS:
        out = subprocess.run(
            [str(BIN / "llama-tokenize"), "-m", str(tiny_gguf["gguf"]), "--stdin", "--ids",
             "--log-disable"],
            input=text, capture_output=True, text=True, check=True,
        )  # fmt: skip
        assert json.loads(out.stdout.strip().splitlines()[-1]) == tok.encode(text).ids, text


def test_gguf_f16_logit_parity(tiny_gguf):
    from edgelm.export.logit_parity import compare, llamacpp_logits, torch_logits_fp16_weights
    from edgelm.export.to_hf import load_edgelm

    toks = np.random.default_rng(0).integers(3, 8192, size=(4, 64))
    toks[:, 0] = 0
    ref = torch_logits_fp16_weights(load_edgelm(tiny_gguf["ckpt"]), toks)
    assert compare(ref, llamacpp_logits(tiny_gguf["gguf"], toks))["pass"]


def test_quantized_files_load(tiny_gguf):
    from edgelm.export.logit_parity import llamacpp_logits

    out = tiny_gguf["tmp"] / "quant_files.json"
    script = str(REPO / "scripts/quantize_all.sh")
    subprocess.run(
        ["bash", script, str(tiny_gguf["gguf"]), str(out)], check=True, capture_output=True
    )
    files = json.loads(out.read_text())["files"]
    assert set(files) == {"F16", "Q8_0", "Q4_K_M"}
    assert files["Q4_K_M"]["bytes"] < files["Q8_0"]["bytes"] < files["F16"]["bytes"]
    toks = np.zeros((1, 16), dtype=np.int64)
    for fmt in ("Q8_0", "Q4_K_M"):
        logits = llamacpp_logits(tiny_gguf["gguf"].parent / files[fmt]["path"], toks)
        assert logits.shape == (1, 16, 8192) and np.isfinite(logits).all()


def test_pin_check_passes():
    if not (BIN / "llama-quantize").exists():
        pytest.skip("binaries not built")
    r = subprocess.run([sys.executable, str(REPO / "scripts/check_llamacpp_pin.py")],
                       capture_output=True, text=True)  # fmt: skip
    assert r.returncode == 0, r.stdout


def test_harness_modes_agree(tiny_gguf):
    from edgelm.export.logit_parity import llamacpp_last_logits, run_tool

    rng = np.random.default_rng(3)
    seqs = [[0, *rng.integers(3, 8192, size=n).tolist()] for n in (5, 17, 9)]
    last = llamacpp_last_logits(tiny_gguf["gguf"], seqs)
    for s, row in zip(seqs, last, strict=True):
        full = run_tool("all", tiny_gguf["gguf"], [s]).reshape(len(s), -1)
        np.testing.assert_allclose(row, full[-1], rtol=0, atol=1e-4)
    gen = run_tool("greedy", tiny_gguf["gguf"], seqs, max_new=4)
    assert [g[0] for g in gen] == [int(np.argmax(r)) for r in last]
    assert all(1 <= len(g) <= 4 for g in gen)
