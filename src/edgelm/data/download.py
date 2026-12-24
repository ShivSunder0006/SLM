"""Download raw TinyStories files from the HF Hub at a pinned revision."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

_FULL_SHA = re.compile(r"^[0-9a-f]{40}$")


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Streaming SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def download_raw(hf_repo: str, files: list[str], revision: str, out_dir: Path) -> dict[str, str]:
    """Download ``files`` of dataset ``hf_repo`` at ``revision`` into ``out_dir``.

    Returns ``{filename: sha256}``. Refuses unpinned revisions: the placeholder ``PIN_ME``, and
    anything that is not a full 40-hex-character commit sha (branches and tags can move).
    Files already present in ``out_dir`` are re-used by ``hf_hub_download``.
    """
    if revision == "PIN_ME" or not _FULL_SHA.match(revision):
        raise ValueError(
            f"revision must be a pinned full commit sha, got {revision!r} "
            "(set 'revision' in configs/data_tinystories.yaml)"
        )
    from huggingface_hub import hf_hub_download

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    for name in files:
        local = hf_hub_download(
            repo_id=hf_repo,
            filename=name,
            repo_type="dataset",
            revision=revision,
            local_dir=out_dir,
        )
        hashes[name] = sha256_file(Path(local))
    return hashes
