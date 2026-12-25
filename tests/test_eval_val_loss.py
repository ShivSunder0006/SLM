"""Phase 7: full-val-set loss (scripts/eval_val_loss.py) on a tiny model, CPU."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from train_helpers import tiny_cfg_dict  # noqa: E402

from edgelm.model.transformer import EdgeLMForCausalLM  # noqa: E402
from edgelm.model.weights_io import save_weights  # noqa: E402
from edgelm.utils.config import load_config  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SEQ = 32


def _load():
    spec = importlib.util.spec_from_file_location("p7_eval", REPO / "scripts/eval_val_loss.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ev = _load()


def make_ckpt(tmp_path: Path, n_val_tokens: int):
    data = tmp_path / "data"
    data.mkdir()
    rng = np.random.default_rng(0)
    rng.integers(3, 512, size=n_val_tokens, dtype=np.uint16).tofile(data / "val.bin")
    step = tmp_path / "ckpt" / "step_7"
    step.mkdir(parents=True)
    cfg_dict = tiny_cfg_dict(data, tmp_path / "ckpt", seq_len=SEQ)
    (step / "config.yaml").write_text(yaml.safe_dump(cfg_dict), encoding="utf-8")
    cfg = load_config(step / "config.yaml")
    torch.manual_seed(0)
    model = EdgeLMForCausalLM(cfg.model)
    save_weights(model, step / "model.safetensors")
    (step / "meta.json").write_text(json.dumps({"step": 7}), encoding="utf-8")
    (step / "COMPLETE").write_text(json.dumps({"step": 7, "files": {}}), encoding="utf-8")
    return data, step, model.eval()


def manual_loss(model, tokens: np.ndarray, n_chunks: int) -> float:
    losses = []
    with torch.no_grad():
        for i in range(n_chunks):
            row = torch.from_numpy(tokens[i * SEQ : i * SEQ + SEQ + 1].astype(np.int64))[None]
            _, loss = model(row[:, :-1], row[:, 1:])
            losses.append(float(loss))
    return sum(losses) / len(losses)


def test_full_val_loss_scores_every_chunk(tmp_path):
    n_chunks = 12
    data, _, model = make_ckpt(tmp_path, n_chunks * SEQ + 1)
    tokens = np.fromfile(data / "val.bin", dtype=np.uint16)
    r = ev.full_val_loss(model, tokens, SEQ, batch=4, device=torch.device("cpu"))
    assert r["n_chunks_total"] == r["n_chunks_scored"] == n_chunks
    assert r["n_target_tokens"] == n_chunks * SEQ and r["amp"] == "fp32"
    assert r["val_loss"] == pytest.approx(manual_loss(model, tokens, n_chunks), rel=1e-5)
    assert r["ppl"] == pytest.approx(math.exp(r["val_loss"]))


def test_full_val_loss_reports_dropped_remainder(tmp_path):
    data, _, model = make_ckpt(tmp_path, 10 * SEQ + 1)
    tokens = np.fromfile(data / "val.bin", dtype=np.uint16)
    r = ev.full_val_loss(model, tokens, SEQ, batch=4, device=torch.device("cpu"))
    assert (r["n_chunks_total"], r["n_chunks_scored"]) == (10, 8)
    assert r["val_loss"] == pytest.approx(manual_loss(model, tokens, 8), rel=1e-5)


def test_cli_on_a_checkpoint(tmp_path, capsys):
    data, step, model = make_ckpt(tmp_path, 8 * SEQ + 1)
    out = tmp_path / "val_full.json"
    assert (
        ev.main(
            [
                "--ckpt",
                str(step.parent),
                "--data-dir",
                str(data),
                "--batch",
                "2",
                "--device",
                "cpu",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    r = json.loads(out.read_text())
    assert r["step"] == 7 and r["split"] == "val" and r["n_chunks_scored"] == 8
    tokens = np.fromfile(data / "val.bin", dtype=np.uint16)
    assert r["val_loss"] == pytest.approx(manual_loss(model, tokens, 8), rel=1e-5)
