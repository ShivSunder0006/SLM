"""Generate tiny synthetic token shards in the Phase 2 layout (no tokenizer, no network).

    python tests/fixtures/make_tiny_shards.py --out /tmp/tiny --vocab-size 8192

Writes ``train.bin``, ``val.bin``, ``test.bin`` (+ ``*_doc_offsets.npy``) and a minimal
``meta.json``. Every document is ``[BOS] random ids in [3, vocab) [EOS]``, so the shards also
pass the BOS/EOS structure checks. Used by the Phase 4 tests and the CPU ``torchrun`` smoke run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from edgelm.data.shards import write_shard
from edgelm.tokenizer.special_tokens import BOS_ID, EOS_ID

N_SPECIAL = 3


def _docs(rng: np.random.Generator, n_docs: int, vocab_size: int, min_len: int, max_len: int):
    for _ in range(n_docs):
        body = rng.integers(N_SPECIAL, vocab_size, size=int(rng.integers(min_len, max_len + 1)))
        yield np.concatenate([[BOS_ID], body, [EOS_ID]])


def make_tiny_shards(
    out_dir: Path,
    vocab_size: int = 512,
    n_train_docs: int = 200,
    n_val_docs: int = 40,
    n_test_docs: int = 20,
    min_len: int = 10,
    max_len: int = 120,
    seed: int = 0,
) -> dict:
    """Write the shards and ``meta.json`` into ``out_dir``; return the meta dict."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    splits = {}
    for split, n_docs in (("train", n_train_docs), ("val", n_val_docs), ("test", n_test_docs)):
        info = write_shard(
            _docs(rng, n_docs, vocab_size, min_len, max_len), out_dir / f"{split}.bin", vocab_size
        )
        splits[split] = {
            "file": f"{split}.bin",
            "offsets_file": info.offsets_path.name,
            "n_tokens": info.n_tokens,
            "n_docs": info.n_docs,
            "sha256": info.sha256,
            "offsets_sha256": info.offsets_sha256,
        }
    meta = {
        "format_version": 1,
        "synthetic": True,
        "vocab_size": vocab_size,
        "dtype": "uint16",
        "document_format": "[BOS] story [EOS]",
        "seed": seed,
        "splits": splits,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--vocab-size", type=int, default=512)
    p.add_argument("--train-docs", type=int, default=200)
    p.add_argument("--val-docs", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    meta = make_tiny_shards(
        args.out, args.vocab_size, args.train_docs, args.val_docs, seed=args.seed
    )
    print(json.dumps({k: v["n_tokens"] for k, v in meta["splits"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
