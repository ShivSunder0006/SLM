"""Shards, verification and the end-to-end pipeline (edgelm.data.shards / pipeline)."""

from __future__ import annotations

import hashlib
import json
import shutil

import numpy as np
import pytest

from edgelm.data.download import sha256_file
from edgelm.data.pipeline import prepare_data
from edgelm.data.shards import (
    ShardVerificationError,
    open_shard,
    read_meta,
    read_offsets,
    verify_shards,
    write_shard,
)
from edgelm.tokenizer.special_tokens import BOS_ID, EOS_ID


def _quiet(_msg: str) -> None:
    pass


def test_write_read_roundtrip(tmp_path):
    docs = [[BOS_ID, 5, 6, EOS_ID], [BOS_ID, 7, EOS_ID], [BOS_ID, 8191, 9, 10, EOS_ID]]
    info = write_shard(docs, tmp_path / "x.bin", vocab_size=8192)
    assert (info.n_docs, info.n_tokens) == (3, 12)
    tokens = open_shard(tmp_path / "x.bin")
    assert tokens.dtype == np.uint16
    assert tokens.tolist() == [t for d in docs for t in d]
    assert read_offsets(tmp_path / "x.bin").tolist() == [0, 4, 7]
    assert info.sha256 == hashlib.sha256((tmp_path / "x.bin").read_bytes()).hexdigest()
    assert info.offsets_sha256 == sha256_file(tmp_path / "x_doc_offsets.npy")


def test_write_shard_rejects_out_of_range_ids(tmp_path):
    with pytest.raises(ValueError, match="out of range"):
        write_shard([[BOS_ID, 8192, EOS_ID]], tmp_path / "x.bin", vocab_size=8192)
    with pytest.raises(ValueError, match="uint16"):
        write_shard([[0]], tmp_path / "y.bin", vocab_size=70000)


@pytest.fixture
def prepared(tmp_path, synthetic_raw_dir, tiny_prep_cfg):
    out = tmp_path / "out"
    meta = prepare_data(
        tiny_prep_cfg, synthetic_raw_dir, out, workers=1, download=False, log=_quiet
    )
    return out, meta


def test_pipeline_outputs_and_verify(prepared, tiny_prep_cfg):
    out, meta = prepared
    report = verify_shards(out)
    assert report["ok"]
    for split in ("train", "val", "test"):
        assert meta["splits"][split]["n_docs"] > 0
        assert report["splits"][split]["max_token_id"] < tiny_prep_cfg.vocab_size
    fc = meta["filter_counts"]
    assert fc["raw"] == 600
    assert fc["drop_short"] == 1 and fc["drop_charset"] == 1 and fc["drop_duplicate"] == 2
    assert fc["final"] == sum(meta["splits"][s]["n_docs"] for s in ("train", "val", "test"))
    assert meta["tokenizer"]["source"] == "train split only"
    assert meta["roundtrip_check"]["n_mismatch"] == 0
    assert meta["roundtrip_check"]["n_checked"] == meta["splits"]["val"]["n_docs"]
    test_txt = (out / "test.txt").read_text(encoding="utf-8")
    assert test_txt.count("\n\n") == meta["splits"]["test"]["n_docs"] - 1
    assert (out / "data_card.md").exists() and (out / "contamination_report.json").exists()


def test_docs_bos_eos_boundaries(prepared):
    out, meta = prepared
    tokens = open_shard(out / "val.bin")
    offsets = read_offsets(out / "val.bin")
    ends = np.append(offsets[1:], len(tokens)) - 1
    assert (tokens[offsets] == BOS_ID).all() and (tokens[ends] == EOS_ID).all()
    assert int((tokens == BOS_ID).sum()) == len(offsets) == int((tokens == EOS_ID).sum())


def test_verify_detects_corruption(prepared):
    out, meta = prepared
    path = out / "val.bin"
    data = bytearray(path.read_bytes())
    data[-2:] = (5).to_bytes(2, "little")  # last EOS -> ordinary token
    path.write_bytes(bytes(data))
    with pytest.raises(ShardVerificationError, match="sha256 mismatch"):
        verify_shards(out)
    m = read_meta(out)
    m["splits"]["val"]["sha256"] = sha256_file(path)  # hide the sha change: structure check
    (out / "meta.json").write_text(json.dumps(m))
    with pytest.raises(ShardVerificationError, match="does not end with EOS"):
        verify_shards(out)


def test_meta_sha256(prepared):
    out, meta = prepared
    assert read_meta(out) == meta
    for info in meta["splits"].values():
        assert sha256_file(out / info["file"]) == info["sha256"]
        assert sha256_file(out / info["offsets_file"]) == info["offsets_sha256"]
    for name, sha in meta["tokenizer"]["files_sha256"].items():
        assert sha256_file(out / "tokenizer" / name) == sha
    assert sha256_file(out / "test.txt") == meta["test_txt"]["sha256"]
    blob = json.dumps(meta)
    assert str(out) not in blob and "\\\\" not in blob  # no absolute paths recorded


def test_determinism_two_runs(tmp_path, synthetic_raw_dir, tiny_prep_cfg):
    outs = []
    for run in ("a", "b"):
        raw = tmp_path / f"raw_{run}"
        shutil.copytree(synthetic_raw_dir, raw)  # different raw path must not matter
        out = tmp_path / f"out_{run}"
        prepare_data(tiny_prep_cfg, raw, out, workers=1, download=False, log=_quiet)
        outs.append(out)
    files_a = sorted(p.relative_to(outs[0]) for p in outs[0].rglob("*") if p.is_file())
    files_b = sorted(p.relative_to(outs[1]) for p in outs[1].rglob("*") if p.is_file())
    assert files_a == files_b and files_a
    for rel in files_a:
        assert (outs[0] / rel).read_bytes() == (outs[1] / rel).read_bytes(), rel


def test_dev_sample_frac(tmp_path, synthetic_raw_dir, tiny_prep_cfg):
    from dataclasses import replace

    cfg = replace(tiny_prep_cfg, vocab_size=300)
    meta = prepare_data(
        cfg,
        synthetic_raw_dir,
        tmp_path / "s",
        sample_frac=0.5,
        workers=1,
        download=False,
        log=_quiet,
    )
    assert 200 < meta["filter_counts"]["after_sample"] < 400
    assert meta["sample_frac"] == 0.5


def _verify_script(repo_root):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "verify_shards_script", repo_root / "scripts" / "verify_shards.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_verify_script_report_path_and_read_only_dir(prepared, repo_root, tmp_path, monkeypatch):
    out, _ = prepared
    script = _verify_script(repo_root)
    report = tmp_path / "elsewhere" / "report.json"
    report.parent.mkdir()
    assert script.main(["--data-dir", str(out), "--parity-docs", "5", "--report", str(report)]) == 0
    assert json.loads(report.read_text())["ok"] is True

    # A read-only data dir (Kaggle /kaggle/input) must not crash the default report write.
    import pathlib

    real_write = pathlib.Path.write_text

    def read_only(self, *a, **k):
        if self.parent == out:
            raise PermissionError(30, "Read-only file system", str(self))
        return real_write(self, *a, **k)

    monkeypatch.setattr(pathlib.Path, "write_text", read_only)
    assert script.main(["--data-dir", str(out), "--parity-docs", "5"]) == 0
