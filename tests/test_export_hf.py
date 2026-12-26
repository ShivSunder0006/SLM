"""Phase 9 step 2: HF export of a tiny random checkpoint (P9-AC1 on CPU, CI)."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from eval_helpers import make_checkpoint, make_eval_data  # noqa: E402
from safetensors import safe_open  # noqa: E402

from edgelm.export.to_hf import HF_PARITY_TOL, TOKENIZER_FILES, export_hf, verify_hf_export  # noqa: E402


def _tok_dir(tmp_path):
    d = make_eval_data(tmp_path) / "tokenizer"
    for name in TOKENIZER_FILES:  # the fixture may ship only tokenizer.json
        if not (d / name).exists():
            (d / name).write_text(json.dumps({"add_bos_token": True}), encoding="utf-8")
    return d


@pytest.mark.parametrize("tied", [True, False])
def test_export_matches_edgelm_and_handles_tying(tmp_path, base_cfg_dict, tied):
    cfg = json.loads(json.dumps(base_cfg_dict))
    cfg["model"]["tie_embeddings"] = tied
    ckpt = make_checkpoint(tmp_path / "ckpt", cfg)
    out = export_hf(ckpt, _tok_dir(tmp_path), tmp_path / "hf")
    with safe_open(str(out / "model.safetensors"), "pt") as f:
        keys = set(f.keys())
    assert ("lm_head.weight" in keys) is (not tied)
    assert "model.embed_tokens.weight" in keys
    hf_cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert hf_cfg["tie_word_embeddings"] is tied and hf_cfg["architectures"] == ["LlamaForCausalLM"]
    gen = json.loads((out / "generation_config.json").read_text(encoding="utf-8"))
    assert (gen["bos_token_id"], gen["eos_token_id"], gen["pad_token_id"]) == (0, 1, 2)
    for name in TOKENIZER_FILES:
        assert (out / name).is_file()
    assert verify_hf_export(out, ckpt, n_seqs=2, seq_len=32) <= HF_PARITY_TOL


def test_cli_writes_result(tmp_path, base_cfg_dict):
    import importlib.util
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("export_cli", repo / "scripts/export_hf.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    ckpt = make_checkpoint(tmp_path / "ckpt", base_cfg_dict)
    res = tmp_path / "res.json"
    args = ["--ckpt", str(ckpt), "--tokenizer-dir", str(_tok_dir(tmp_path)),
            "--out", str(tmp_path / "hf"), "--result", str(res)]  # fmt: skip
    assert cli.main(args) == 0
    r = json.loads(res.read_text(encoding="utf-8"))
    assert r["P9-AC1"] is True and r["hf_parity_max_abs"] <= HF_PARITY_TOL
