"""uint16 token shards: ``{split}.bin`` + ``{split}_doc_offsets.npy`` + ``meta.json``.

- ``{split}.bin``: raw little-endian uint16 token ids, documents back to back.
- ``{split}_doc_offsets.npy``: int64 start offset of each document (``n_docs`` entries); a doc
  ends where the next starts (the last ends at ``n_tokens``).
- Every document is ``[BOS] story-tokens [EOS]``.
"""

from __future__ import annotations

import hashlib
import json
import os
from array import array
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from edgelm.data.download import sha256_file
from edgelm.tokenizer.special_tokens import BOS_ID, EOS_ID

DTYPE = np.uint16
META_FILE = "meta.json"
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class ShardInfo:
    n_tokens: int
    n_docs: int
    sha256: str
    offsets_path: Path
    offsets_sha256: str


def offsets_path_for(path: Path) -> Path:
    path = Path(path)
    return path.with_name(f"{path.stem}_doc_offsets.npy")


def write_shard(docs: Iterable[Sequence[int]], path: Path, vocab_size: int) -> ShardInfo:
    """Write documents (token-id sequences) to ``path`` and its offsets file, atomically."""
    if vocab_size > 65536:
        raise ValueError("uint16 shards need vocab_size <= 65536")
    path = Path(path)
    off_path = offsets_path_for(path)
    tmp = path.with_name(path.name + ".tmp")
    h = hashlib.sha256()
    offsets = array("q")
    n_tokens = 0
    with open(tmp, "wb") as f:
        for doc in docs:
            arr = np.asarray(doc)
            if arr.ndim != 1 or len(arr) == 0:
                raise ValueError("each document must be a non-empty 1-D sequence of ids")
            if int(arr.min()) < 0 or int(arr.max()) >= vocab_size:
                raise ValueError(f"token id out of range [0, {vocab_size}) in document")
            buf = arr.astype("<u2", copy=False).tobytes()
            offsets.append(n_tokens)
            n_tokens += len(arr)
            f.write(buf)
            h.update(buf)
    os.replace(tmp, path)
    off_arr = np.frombuffer(offsets, dtype=np.int64) if len(offsets) else np.zeros(0, np.int64)
    off_tmp = off_path.with_name(off_path.name + ".tmp.npy")
    np.save(off_tmp, off_arr)
    os.replace(off_tmp, off_path)
    return ShardInfo(
        n_tokens=n_tokens,
        n_docs=len(offsets),
        sha256=h.hexdigest(),
        offsets_path=off_path,
        offsets_sha256=sha256_file(off_path),
    )


def encode_stories(tok, stories: Iterable[str], batch_size: int = 1024) -> Iterator[np.ndarray]:
    """Yield ``tok.encode(story).ids + [EOS]`` per story (BOS comes from the post-processor)."""
    batch: list[str] = []

    def flush() -> Iterator[np.ndarray]:
        for enc in tok.encode_batch(batch):
            ids = enc.ids
            if not ids or ids[0] != BOS_ID:
                raise RuntimeError("tokenizer post-processor did not prepend BOS")
            yield np.asarray([*ids, EOS_ID], dtype=np.int64)

    for s in stories:
        batch.append(s)
        if len(batch) >= batch_size:
            yield from flush()
            batch = []
    if batch:
        yield from flush()


def open_shard(path: Path) -> np.memmap:
    """Read-only uint16 memmap of a shard."""
    path = Path(path)
    if path.stat().st_size == 0:
        return np.zeros(0, dtype=DTYPE)  # type: ignore[return-value]
    return np.memmap(path, dtype="<u2", mode="r")


def read_offsets(path: Path) -> np.ndarray:
    return np.load(offsets_path_for(path))


def read_meta(directory: Path) -> dict:
    return json.loads((Path(directory) / META_FILE).read_text(encoding="utf-8"))


def doc_lengths(offsets: np.ndarray, n_tokens: int) -> np.ndarray:
    return np.diff(np.append(offsets, n_tokens))


def token_counts(tokens: np.ndarray, vocab_size: int, chunk: int = 1 << 24) -> np.ndarray:
    """Histogram of token ids (int64, length ``vocab_size``), computed in chunks."""
    counts = np.zeros(vocab_size, dtype=np.int64)
    for start in range(0, len(tokens), chunk):
        counts += np.bincount(tokens[start : start + chunk], minlength=vocab_size)[:vocab_size]
    return counts


class ShardVerificationError(RuntimeError):
    pass


def verify_shards(directory: Path) -> dict:
    """Check shards against ``meta.json``. Returns a report; raises on any failure.

    Checks per split: file and offsets SHA-256, token/doc counts, monotone offsets, every
    token id < vocab_size, every doc starts with BOS and ends with EOS, and BOS/EOS occur
    only there (their total counts equal n_docs). Also checks the tokenizer SHA-256.
    """
    directory = Path(directory)
    meta = read_meta(directory)
    vocab_size = int(meta["vocab_size"])
    errors: list[str] = []
    report: dict = {"vocab_size": vocab_size, "splits": {}}

    tok_meta = meta.get("tokenizer", {})
    for name, expected in tok_meta.get("files_sha256", {}).items():
        actual = sha256_file(directory / "tokenizer" / name)
        if actual != expected:
            errors.append(f"tokenizer/{name}: sha256 {actual} != meta {expected}")

    for split, info in meta["splits"].items():
        path = directory / info["file"]
        off_path = directory / info["offsets_file"]
        if sha256_file(path) != info["sha256"]:
            errors.append(f"{split}: {info['file']} sha256 mismatch")
        if sha256_file(off_path) != info["offsets_sha256"]:
            errors.append(f"{split}: {info['offsets_file']} sha256 mismatch")
        tokens = open_shard(path)
        offsets = np.load(off_path)
        n_tokens, n_docs = len(tokens), len(offsets)
        if n_tokens != info["n_tokens"]:
            errors.append(f"{split}: n_tokens {n_tokens} != meta {info['n_tokens']}")
        if n_docs != info["n_docs"]:
            errors.append(f"{split}: n_docs {n_docs} != meta {info['n_docs']}")
        split_report = {"n_tokens": n_tokens, "n_docs": n_docs, "max_token_id": None}
        if n_docs:
            lengths = doc_lengths(offsets, n_tokens)
            if offsets[0] != 0 or (lengths < 2).any():
                errors.append(f"{split}: offsets must start at 0 and each doc needs >= 2 tokens")
            else:
                ends = np.append(offsets[1:], n_tokens) - 1
                if not (tokens[offsets] == BOS_ID).all():
                    errors.append(f"{split}: a document does not start with BOS")
                if not (tokens[ends] == EOS_ID).all():
                    errors.append(f"{split}: a document does not end with EOS")
            max_id = max(int(tokens[s : s + (1 << 24)].max()) for s in range(0, n_tokens, 1 << 24))
            split_report["max_token_id"] = max_id
            if max_id >= vocab_size:
                errors.append(f"{split}: max token id {max_id} >= vocab_size {vocab_size}")
            else:
                counts = token_counts(tokens, vocab_size)
                if counts[BOS_ID] != n_docs or counts[EOS_ID] != n_docs:
                    errors.append(
                        f"{split}: BOS count {counts[BOS_ID]} / EOS count {counts[EOS_ID]} "
                        f"!= n_docs {n_docs} (special tokens inside documents)"
                    )
        report["splits"][split] = split_report

    if errors:
        raise ShardVerificationError("; ".join(errors))
    report["ok"] = True
    return report
