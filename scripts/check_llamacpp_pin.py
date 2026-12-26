"""P9-AC8: one llama.cpp commit everywhere (submodule, built binaries, Android CMake source).

    python scripts/check_llamacpp_pin.py [--bin-dir build/llamacpp/bin]

Checks that the submodule HEAD is the pinned commit (tag b13683), that every built tool reports
that commit in ``--version``, and, if ``android/app/src/main/cpp/CMakeLists.txt`` exists, that it
builds from ``third_party/llama.cpp``. Exit 0 only when every check passes.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PINNED_COMMIT = "d5805a3"  # tag b13683 (CLAUDE.md, ADR-002)
PINNED_BUILD = 13683
TOOLS = ("llama-tokenize", "llama-perplexity", "llama-quantize", "llama-bench", "llama-completion")
ANDROID_CMAKE = REPO / "android/app/src/main/cpp/CMakeLists.txt"


def submodule_commit() -> str:
    out = subprocess.run(
        ["git", "-C", str(REPO / "third_party/llama.cpp"), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return out.stdout.strip()


def binary_version(path: Path) -> tuple[int | None, str | None]:
    # llama-quantize has no --version at b13683; it prints the same banner when it starts a job,
    # so give it an empty input that fails right after the banner.
    if path.name == "llama-quantize":
        cmd = [str(path), "/dev/null", "/tmp/edgelm-pin-check.gguf", "Q8_0"]
    else:
        cmd = [str(path), "--version"]
    out = subprocess.run(cmd, capture_output=True, text=True)
    m = re.search(r"build (\d+), commit ([0-9a-f]+)", out.stdout + out.stderr)
    return (int(m[1]), m[2]) if m else (None, None)


def check(bin_dir: Path) -> dict:
    res: dict = {"pinned_commit": PINNED_COMMIT, "pinned_build": PINNED_BUILD, "errors": []}
    sub = submodule_commit()
    res["submodule_commit"] = sub
    if not sub.startswith(PINNED_COMMIT):
        res["errors"].append(f"submodule at {sub}, expected {PINNED_COMMIT}")
    res["binaries"] = {}
    for t in TOOLS:
        p = bin_dir / t
        if not p.exists():
            res["errors"].append(f"missing binary {p}")
            continue
        build, commit = binary_version(p)
        res["binaries"][t] = {"build": build, "commit": commit}
        if build != PINNED_BUILD or not (commit and sub.startswith(commit)):
            res["errors"].append(f"{t}: build {build} commit {commit}")
    if ANDROID_CMAKE.exists():
        text = ANDROID_CMAKE.read_text(encoding="utf-8")
        ok = "third_party/llama.cpp" in text.replace("\\", "/")
        res["android_cmake"] = "references third_party/llama.cpp" if ok else "does not"
        if not ok:
            res["errors"].append("Android CMakeLists.txt does not build from third_party/llama.cpp")
    else:
        res["android_cmake"] = "absent (checked again in Phase 10)"
    res["ok"] = not res["errors"]
    return res


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--bin-dir", type=Path, default=REPO / "build/llamacpp/bin")
    args = p.parse_args(argv)
    res = check(args.bin_dir)
    print(json.dumps(res, indent=2))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
