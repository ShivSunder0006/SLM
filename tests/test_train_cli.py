"""End-to-end CPU smoke test of the CLI scripts: ``torchrun --nproc_per_node=2
scripts/train.py`` with gloo on synthetic shards, a stop, a resume, then
``verify_checkpoint.py`` and ``preflight.py``."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest
import yaml

pytest.importorskip("torch")

from train_helpers import tiny_cfg_dict  # noqa: E402

from edgelm.training.checkpoint import find_latest_complete  # noqa: E402

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="torchrun + gloo smoke test runs on Linux (CI / container)"
)


def _env(repo_root):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(repo_root / "src"), env.get("PYTHONPATH", "")])
    env["WANDB_MODE"] = "disabled"
    env["OMP_NUM_THREADS"] = "1"
    return env


def _run(args, repo_root, timeout=300):
    return subprocess.run(
        [sys.executable, *args],
        cwd=repo_root,
        env=_env(repo_root),
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def test_torchrun_train_stop_resume_verify(tiny_data, tmp_path, repo_root):
    ckpt = tmp_path / "ckpt"
    cfg_path = tmp_path / "tiny.yaml"
    # tokens/step = 2 micro x 1 accum x 2 ranks x 32 = 128 -> 10 steps
    cfg_path.write_text(
        yaml.safe_dump(tiny_cfg_dict(tiny_data, ckpt, total_tokens=1280, ckpt_every=4)),
        encoding="utf-8",
    )
    torchrun = ["-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2"]
    common = ["scripts/train.py", "--config", str(cfg_path), "--no-wandb", "--device", "cpu"]

    first = _run([*torchrun, *common, "--stop-after-steps", "6"], repo_root)
    assert first.returncode == 0, first.stdout[-3000:] + first.stderr[-3000:]
    assert find_latest_complete(ckpt).name == "step_6"

    pre = _run(
        ["scripts/preflight.py", "--config", str(cfg_path), "--tok-per-s", "1280"], repo_root
    )
    assert pre.returncode == 0, pre.stderr
    report = json.loads(pre.stdout)
    assert report["resume_step"] == 6 and report["total_steps"] == 10
    assert report["remaining_steps"] == 4 and report["projected_stop_step"] == 10
    assert report["config_hash_matches"] is True

    second = _run([*torchrun, *common, "--resume", "auto"], repo_root)
    assert second.returncode == 0, second.stdout[-3000:] + second.stderr[-3000:]
    summary = json.loads(second.stdout.split("[edgelm] summary ", 1)[1].splitlines()[0])
    assert summary["step"] == 10 and summary["stop_reason"] == "done"
    assert summary["resumed_from"].endswith("step_6")

    ver = _run(
        ["scripts/verify_checkpoint.py", "--path", str(ckpt), "--expect-step-ge", "10"], repo_root
    )
    assert ver.returncode == 0, ver.stdout + ver.stderr
    assert json.loads(ver.stdout)["ok"] is True

    # tampering is detected
    (find_latest_complete(ckpt) / "config.yaml").write_text("tampered", encoding="utf-8")
    bad = _run(["scripts/verify_checkpoint.py", "--path", str(ckpt)], repo_root)
    assert bad.returncode != 0
