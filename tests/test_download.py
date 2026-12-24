"""Download guard rails (edgelm.data.download); HfApi/hf_hub_download are mocked."""

from __future__ import annotations

import hashlib
import sys
import types

import pytest

from edgelm.data.download import download_raw

SHA = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"


@pytest.mark.parametrize(
    "revision", ["PIN_ME", "main", "f54c09f", "F54C09FD23315A6F9C86F9DC80F725DE7D8F9C64"]
)
def test_refuses_unpinned_revision(tmp_path, revision):
    with pytest.raises(ValueError, match="pinned"):
        download_raw("roneneldan/TinyStories", ["a.txt"], revision, tmp_path)


def test_download_records_sha256(tmp_path, monkeypatch):
    calls = []

    def fake_download(repo_id, filename, *, repo_type, revision, local_dir):
        calls.append((repo_id, filename, repo_type, revision))
        path = local_dir / filename
        path.write_bytes(filename.encode())
        return str(path)

    fake = types.ModuleType("huggingface_hub")
    fake.hf_hub_download = fake_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    out = download_raw("roneneldan/TinyStories", ["a.txt", "b.txt"], SHA, tmp_path)
    assert calls == [
        ("roneneldan/TinyStories", "a.txt", "dataset", SHA),
        ("roneneldan/TinyStories", "b.txt", "dataset", SHA),
    ]
    assert out == {n: hashlib.sha256(n.encode()).hexdigest() for n in ("a.txt", "b.txt")}
