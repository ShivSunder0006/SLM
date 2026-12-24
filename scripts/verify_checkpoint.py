"""Verify a training checkpoint on CPU.

    python scripts/verify_checkpoint.py --path /kaggle/working/ckpt/step_1200
    python scripts/verify_checkpoint.py --path /kaggle/working/ckpt          # newest in a root
    python scripts/verify_checkpoint.py --repo-id <user>/edgelm-ckpt --expect-step-ge 1000

Checks: the ``COMPLETE`` marker and the SHA-256 of every file it lists; the step in the dir
name, ``COMPLETE``, ``meta.json`` and ``train_state.pt`` agree; the stored config reproduces
the stored config hash; the weights load into a model built from that config and are finite;
optionally the step is at least ``--expect-step-ge``. Prints a JSON report; exit 0 iff all pass.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import torch

from edgelm.model.transformer import EdgeLMForCausalLM
from edgelm.model.weights_io import load_weights
from edgelm.training.checkpoint import (
    COMPLETE,
    CONFIG_FILE,
    MODEL_FILE,
    STATE_FILE,
    file_sha256,
    find_latest_complete,
    is_complete,
    read_ckpt_meta,
    step_of,
)
from edgelm.utils.config import config_hash, load_config


def verify(path: Path, expect_step_ge: int | None = None) -> dict:
    path = Path(path)
    if not is_complete(path) and find_latest_complete(path) is not None:
        path = find_latest_complete(path)  # a checkpoint root was given
    errors: list[str] = []
    report: dict = {"path": str(path)}
    if not is_complete(path):
        return {**report, "ok": False, "errors": [f"no {COMPLETE} marker or not a step_<N> dir"]}

    complete = json.loads((path / COMPLETE).read_text(encoding="utf-8"))
    for name, expected in complete.get("files", {}).items():
        f = path / name
        if not f.is_file():
            errors.append(f"{name}: listed in {COMPLETE} but missing")
        elif file_sha256(f) != expected:
            errors.append(f"{name}: sha256 mismatch")
    for required in (MODEL_FILE, STATE_FILE, CONFIG_FILE, "meta.json"):
        if required not in complete.get("files", {}):
            errors.append(f"{required} not listed in {COMPLETE}")

    meta = read_ckpt_meta(path)
    blob = torch.load(path / STATE_FILE, map_location="cpu", weights_only=True)
    steps = {
        "dir": step_of(path),
        "complete": complete.get("step"),
        "meta": meta.get("step"),
        "train_state": blob["train_state"]["step"],
    }
    report["step"] = steps["dir"]
    report["tokens_seen"] = blob["train_state"]["tokens_seen"]
    report["val_loss"] = meta.get("val_loss")
    if len(set(steps.values())) != 1:
        errors.append(f"step disagreement: {steps}")
    if expect_step_ge is not None and (steps["dir"] or 0) < expect_step_ge:
        errors.append(f"step {steps['dir']} < expected {expect_step_ge}")

    report["config_hash"] = meta.get("config_hash")
    try:
        cfg = load_config(path / CONFIG_FILE)
    except (ValueError, TypeError, OSError) as exc:
        cfg = None
        errors.append(f"stored config does not load: {exc}")
    if cfg is not None:
        if config_hash(cfg) != meta.get("config_hash"):
            errors.append("stored config does not reproduce meta.json config_hash")
        model = EdgeLMForCausalLM(cfg.model)
        try:
            load_weights(model, path / MODEL_FILE, strict=True)
            bad = [n for n, p in model.named_parameters() if not torch.isfinite(p).all()]
            if bad:
                errors.append(f"non-finite weights in {bad[:5]}")
        except (RuntimeError, ValueError) as exc:
            errors.append(f"weights do not load: {exc}")
    report["git_commit"] = meta.get("git_commit")
    report["ok"] = not errors
    report["errors"] = errors
    return report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--path", type=Path, help="a step_<N> dir, or a checkpoint root")
    src.add_argument("--repo-id", help="download the newest Hub checkpoint first (HF_TOKEN env)")
    p.add_argument("--expect-step-ge", type=int)
    args = p.parse_args(argv)

    if args.repo_id:
        from edgelm.training.hub_sync import HubSync

        with tempfile.TemporaryDirectory() as tmp:
            hub = HubSync(args.repo_id, token=os.environ.get("HF_TOKEN"))
            try:
                path = hub.download_latest(Path(tmp))
            finally:
                hub.close()
            if path is None:
                print(json.dumps({"ok": False, "errors": ["no complete Hub checkpoint"]}))
                return 1
            report = verify(path, args.expect_step_ge)
    else:
        report = verify(args.path, args.expect_step_ge)
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
