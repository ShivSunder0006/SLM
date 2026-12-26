"""Export a checkpoint to a Hugging Face Llama directory and check it (P9-AC1).

    python scripts/export_hf.py --ckpt <step dir> --tokenizer-dir <dir> --out <dir> \\
        [--result benchmarks/results/export_hf.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from edgelm.export.to_hf import HF_PARITY_TOL, export_hf, verify_hf_export
from edgelm.training.checkpoint import MODEL_FILE, file_sha256


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--tokenizer-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dtype", default="float32", choices=("float32", "float16"))
    p.add_argument("--result", type=Path)
    args = p.parse_args(argv)

    out = export_hf(args.ckpt, args.tokenizer_dir, args.out, args.dtype)
    max_abs = verify_hf_export(out, args.ckpt) if args.dtype == "float32" else None
    res = {
        "checkpoint_sha256": file_sha256(args.ckpt / MODEL_FILE),
        "export_dir": str(out),
        "dtype": args.dtype,
        "model_safetensors_sha256": file_sha256(out / "model.safetensors"),
        "hf_parity_max_abs": max_abs,
        "tolerance": HF_PARITY_TOL,
        "P9-AC1": None if max_abs is None else max_abs <= HF_PARITY_TOL,
    }
    print(json.dumps(res, indent=2))
    if args.result:
        args.result.parent.mkdir(parents=True, exist_ok=True)
        args.result.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return 0 if res["P9-AC1"] in (True, None) else 1


if __name__ == "__main__":
    sys.exit(main())
