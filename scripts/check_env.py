"""Print the runtime environment (Python, torch/CUDA, GPUs, disk, key library versions).

Usage: python scripts/check_env.py

Only queries devices; it never allocates GPU memory. Always exits 0, so a missing or broken
library is reported rather than raised.
"""

from __future__ import annotations

import importlib.metadata
import os
import platform
import shutil
import sys

LIBS = ("numpy", "tokenizers", "safetensors", "wandb", "huggingface_hub", "pyyaml")


def _version(dist: str) -> str:
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def _report_torch() -> None:
    try:
        import torch
    except Exception as exc:  # ImportError, or OSError when a DLL is blocked
        print(f"torch: unavailable ({type(exc).__name__}: {exc})")
        return

    print(f"torch: {torch.__version__}")
    print(f"torch CUDA build: {torch.version.cuda}")
    cuda_ok = torch.cuda.is_available()
    print(f"CUDA available: {cuda_ok}")
    cudnn = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
    print(f"cuDNN: {cudnn}")
    count = torch.cuda.device_count() if cuda_ok else 0
    print(f"GPU count: {count}")
    for i in range(count):
        props = torch.cuda.get_device_properties(i)
        print(
            f"  GPU {i}: {props.name}, {props.total_memory / 2**30:.2f} GiB, "
            f"sm{props.major}{props.minor}"
        )


def _report_disk() -> None:
    target = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()
    usage = shutil.disk_usage(target)
    print(f"disk free at {target}: {usage.free / 2**30:.2f} GiB of {usage.total / 2**30:.2f} GiB")


def main() -> int:
    print(f"python: {sys.version.split()[0]} ({platform.platform()})")
    _report_torch()
    _report_disk()
    for lib in LIBS:
        print(f"{lib}: {_version(lib)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
