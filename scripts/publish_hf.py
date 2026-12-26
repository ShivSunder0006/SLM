"""Publish the release to the Hugging Face Hub and verify every file's hash (P11-AC3).

    # 1. record the hashes the model card lists (writes benchmarks/results/release_files.json)
    python scripts/publish_hf.py --write-manifest
    # 2. see exactly what would be uploaded; needs no token and no network
    python scripts/publish_hf.py --repo-id <user>/edgelm-100m --dry-run
    # 3. upload (HF_TOKEN from the environment) and verify. Private unless --public is given.
    python scripts/publish_hf.py --repo-id <user>/edgelm-100m [--public]

All files go up in one commit, so a failed upload leaves the repo as it was; rerun it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MANIFEST = "release_files.json"
HF_FILES = ("config.json", "generation_config.json", "model.safetensors", "special_tokens_map.json",
            "tokenizer.json", "tokenizer_config.json")  # fmt: skip
EVAL_FILES = ("eval_100m.json", "generations_100m.json", "scaling.json", "ablations.json",
              "pretrain_summary.json", "export_parity.json", "quant_files.json",
              "quant_quality.json", "cpu_bench.json", "relative_scoring.json")  # fmt: skip


def lf(path: Path) -> bytes:
    """Text file bytes with LF endings, so a Windows checkout gives the same hash."""
    return path.read_bytes().replace(b"\r\n", b"\n")


def sha256(source: Path | bytes) -> str:
    if isinstance(source, bytes):
        return hashlib.sha256(source).hexdigest()
    h = hashlib.sha256()
    with open(source, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_blob_id(data: bytes) -> str:
    """The Hub reports this id, not a SHA-256, for files stored outside LFS."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def collect(hf_dir: Path, gguf_dir: Path, results: Path) -> dict[str, Path | bytes]:
    """Path in the repo -> local file, or bytes for text files taken from git."""
    quant = json.loads((results / "quant_files.json").read_text("utf-8"))["files"]
    files: dict[str, Path | bytes] = {n: hf_dir / n for n in HF_FILES}
    files |= {f"gguf/{q['path']}": gguf_dir / q["path"] for q in quant.values()}
    if missing := [str(p) for p in files.values() if not p.is_file()]:
        raise FileNotFoundError(f"missing release files: {missing}")
    for q in quant.values():
        if (got := sha256(gguf_dir / q["path"])) != q["sha256"]:
            raise ValueError(f"{q['path']}: SHA-256 {got} differs from quant_files.json")
    files |= {f"eval/{n}": lf(results / n) for n in EVAL_FILES}
    return files


def size(source: Path | bytes) -> int:
    return len(source) if isinstance(source, bytes) else source.stat().st_size


def manifest(files: dict[str, Path | bytes]) -> dict:
    return {"files": {n: {"bytes": size(s), "sha256": sha256(s)} for n, s in files.items()}}


def verify(api, repo_id: str, files: dict[str, Path | bytes], revision: str | None = None) -> None:
    """Compare every remote file with the local one. Raises on any difference."""
    info = api.model_info(repo_id, revision=revision, files_metadata=True)
    remote = {s.rfilename: s for s in info.siblings}
    bad = []
    for name, source in files.items():
        r = remote.get(name)
        if r is None:
            bad.append(f"{name}: not on the Hub")
        elif r.lfs is not None:
            if r.lfs.sha256 != sha256(source):
                bad.append(f"{name}: SHA-256 differs")
        elif r.blob_id != git_blob_id(source if isinstance(source, bytes) else source.read_bytes()):
            bad.append(f"{name}: content differs")
    if bad:
        raise RuntimeError("verification failed:\n  " + "\n  ".join(bad))


def main(argv=None, api=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--repo-id")
    p.add_argument("--hf-dir", type=Path, default=REPO / "build/partb/hf")
    p.add_argument("--gguf-dir", type=Path, default=REPO / "build/partb")
    p.add_argument("--results-dir", type=Path, default=REPO / "benchmarks/results")
    p.add_argument("--card", type=Path, default=REPO / "MODEL_CARD.md")
    p.add_argument("--write-manifest", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--public", action="store_true", help="create the repo public")
    a = p.parse_args(argv)

    files = collect(a.hf_dir, a.gguf_dir, a.results_dir)
    found, path = manifest(files), a.results_dir / MANIFEST
    if a.write_manifest:
        path.write_text(json.dumps(found, indent=2) + "\n", "utf-8", newline="\n")
        print(f"wrote {path} ({len(files)} files)")
        return 0
    if not a.repo_id:
        p.error("--repo-id is required")
    if not path.is_file() or json.loads(path.read_text("utf-8")) != found:
        raise ValueError(f"{MANIFEST} is out of date: run --write-manifest, then render_docs.py")
    files["README.md"] = lf(a.card)
    for name, source in files.items():
        print(f"{size(source):>12,}  {sha256(source)[:12]}  {name}")
    if a.dry_run:
        print(f"dry run: {len(files)} files, nothing uploaded")
        return 0

    from huggingface_hub import CommitOperationAdd, HfApi

    if api is None:
        if not os.environ.get("HF_TOKEN"):
            raise RuntimeError("set HF_TOKEN in the environment")
        api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(a.repo_id, private=not a.public, exist_ok=True)
    ops = [CommitOperationAdd(path_in_repo=n, path_or_fileobj=s) for n, s in files.items()]
    commit = api.create_commit(a.repo_id, ops, commit_message="EdgeLM-100M release")
    verify(api, a.repo_id, files, commit.oid)
    print(f"uploaded and verified {len(files)} files at {a.repo_id}@{commit.oid[:9]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
