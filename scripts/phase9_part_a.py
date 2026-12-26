"""Phase 9 Part A: the export pipeline on random-init models (tiny and 100M), one results file.

    python scripts/phase9_part_a.py --tokenizer-dir <dir> \\
        --out benchmarks/results/phase9_part_a.json

For each size: random checkpoint → HF export + parity (AC1) → GGUF F16 via the pre-tokenizer
wrapper → metadata (AC2) → stress-string tokenizer parity → F16 logit parity on 16 × 128
random tokens (AC4 thresholds) → Q8_0 / Q4_K_M sizes and hashes. Random weights: these check
the pipeline, not quantization quality (Part B measures that on step_8170). Runs in edgelm-dev.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
BIN = REPO / "build/llamacpp/bin"
CONV_PY = "/opt/llamaconv/bin/python"
STRESS = [
    "Once upon a time, there was a girl.",
    "It's 3 o'clock.  Two  spaces\nand a newline.",
    "Numbers: 12345 and 3.14!",
    'Tom said, "I\'m here."\n\nThe end.',
    " leading space",
    "tabs\tand\t\ttabs",
]


def run_size(size: str, tok_dir: Path, work: Path) -> dict:
    import make_random_checkpoint

    from edgelm.export.gguf_checks import check_metadata, read_gguf_metadata
    from edgelm.export.logit_parity import compare, llamacpp_logits, torch_logits_fp16_weights
    from edgelm.export.to_hf import export_hf, load_edgelm, verify_hf_export
    from edgelm.utils.config import load_config

    d = work / size
    ckpt = make_random_checkpoint.make(size, d / "ckpt")
    hf = export_hf(ckpt, tok_dir, d / "hf")
    res: dict = {"hf_parity_max_abs": verify_hf_export(hf, ckpt)}
    conv = [CONV_PY, str(REPO / "scripts/convert_with_edgelm_pretok.py")]
    h = subprocess.run([*conv, "--print-hash", str(hf)], check=True, capture_output=True, text=True)
    res["pretok_hash"] = h.stdout.strip().splitlines()[-1]
    gguf = d / f"{size}-f16.gguf"
    subprocess.run(
        [
            *conv,
            str(hf),
            "--outtype",
            "f16",
            "--outfile",
            str(gguf),
            "--pretok-hash",
            res["pretok_hash"],
        ],
        check=True,
        capture_output=True,
    )
    cfg = load_config(ckpt / "config.yaml").model
    res["metadata_errors"] = check_metadata(read_gguf_metadata(gguf), cfg)

    tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
    same = 0
    for text in STRESS:
        out = subprocess.run(
            [str(BIN / "llama-tokenize"), "-m", str(gguf), "--stdin", "--ids", "--log-disable"],
            input=text, capture_output=True, text=True, check=True,
        )  # fmt: skip
        same += json.loads(out.stdout.strip().splitlines()[-1]) == tok.encode(text).ids
    res["stress_strings_identical"] = f"{same}/{len(STRESS)}"

    toks = np.random.default_rng(0).integers(3, 8192, size=(16, 128))
    toks[:, 0] = 0
    ref = torch_logits_fp16_weights(load_edgelm(ckpt), toks)
    res["f16_parity"] = compare(ref, llamacpp_logits(gguf, toks, threads=8))
    res["f16_parity"]["reference_logit_std"] = float(ref.std())

    qjson = d / "quant_files.json"
    subprocess.run(["bash", str(REPO / "scripts/quantize_all.sh"), str(gguf), str(qjson)],
                   check=True, capture_output=True)  # fmt: skip
    res["files"] = json.loads(qjson.read_text())["files"]
    res["n_params"] = sum(p.numel() for p in load_edgelm(ckpt).parameters())
    return res


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--tokenizer-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--work", type=Path, default=REPO / "build/parta_run")
    args = p.parse_args(argv)
    shutil.rmtree(args.work, ignore_errors=True)
    import torch

    from edgelm.training.checkpoint import file_sha256, git_commit

    pin = subprocess.run([sys.executable, str(REPO / "scripts/check_llamacpp_pin.py")],
                         capture_output=True, text=True)  # fmt: skip
    result = {
        "phase": "9 Part A (random-init weights; pipeline check, not quality)",
        "env": {
            "where": "edgelm-dev Docker container (ADR-024)",
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "git_commit": git_commit(),
        },
        "tokenizer_dir": str(args.tokenizer_dir),
        "tokenizer_sha256": file_sha256(args.tokenizer_dir / "tokenizer.json"),
        "pin_check": json.loads(pin.stdout),
        "sizes": {s: run_size(s, args.tokenizer_dir, args.work) for s in ("tiny", "100m")},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for s, r in result["sizes"].items():
        print(s, r["hf_parity_max_abs"], r["metadata_errors"], r["stress_strings_identical"],
              {k: r["f16_parity"][k] for k in ("top1_agreement", "mean_kl", "max_abs", "pass")},
              {f: v["bytes"] for f, v in r["files"].items()})  # fmt: skip
    print("pin ok:", result["pin_check"]["ok"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
