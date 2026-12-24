"""Verify prepared shards against meta.json (roadmap Phase 2, P2-AC4/P2-AC5).

Usage:
  python scripts/verify_shards.py --data-dir data/out [--parity-docs 1000]

Checks SHA-256s, counts, token ids < vocab_size, BOS/EOS at document boundaries only.
If transformers is installed, also checks that AutoTokenizer gives the same ids as
tokenizers on the first --parity-docs val documents (decoded from the val shard).
Writes the report to --report (default <data-dir>/verify_report.json; if that directory is
read-only, e.g. a Kaggle input mount, the report is only printed) and exits 1 on any failure.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from edgelm.data.shards import ShardVerificationError, doc_lengths, open_shard, verify_shards
from edgelm.tokenizer.special_tokens import SPECIAL_TOKENS
from edgelm.tokenizer.train_tokenizer import load_tokenizer


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--data-dir", required=True, type=Path)
    p.add_argument("--parity-docs", type=int, default=1000)
    p.add_argument("--report", type=Path, help="where to write the JSON report")
    args = p.parse_args(argv)
    d = args.data_dir

    try:
        report = verify_shards(d)
    except ShardVerificationError as exc:
        print(f"FAIL: {exc}")
        return 1

    tok = load_tokenizer(d / "tokenizer")
    report["tokenizer"] = {
        "vocab_size": tok.get_vocab_size(),
        "special_ids": {t: tok.token_to_id(t) for t in SPECIAL_TOKENS},
    }
    ok = report["tokenizer"]["vocab_size"] == report["vocab_size"] and [
        tok.token_to_id(t) for t in SPECIAL_TOKENS
    ] == [0, 1, 2]

    try:
        from edgelm.tokenizer.hf_files import autotokenizer_parity

        tokens = open_shard(d / "val.bin")
        offsets = np.load(d / "val_doc_offsets.npy")
        lengths = doc_lengths(offsets, len(tokens))
        texts = [
            tok.decode(tokens[o : o + n].tolist())
            for o, n in zip(offsets[: args.parity_docs], lengths[: args.parity_docs], strict=True)
        ]
        parity = autotokenizer_parity(d / "tokenizer", texts)
        report["autotokenizer_parity"] = parity
        ok = ok and parity["n_mismatch"] == 0
    except ImportError:
        report["autotokenizer_parity"] = "skipped (transformers not installed)"

    report["ok"] = bool(ok)
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    out = args.report or d / "verify_report.json"
    try:
        out.write_text(text)
    except OSError as exc:  # read-only input mount
        print(f"note: report not written to {out} ({exc.strerror}); printed below")
    print(text, end="")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
