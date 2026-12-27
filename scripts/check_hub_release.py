"""P11-AC3: download the published model into a fresh environment and check that it works.

Run in a new container; HF_TOKEN is needed only while the repo is private:

    docker run --rm -e HF_TOKEN -v C:/Slm:/repo:ro -v C:/Slm/build/hub_check:/out python:3.11 \\
        sh /repo/scripts/check_hub_release.sh <user>/edgelm-100m

Checks every file's SHA-256 against release_files.json, generates with transformers, and runs the
Q8_0 GGUF with the pinned llama.cpp build. Writes hub_check.json to --out.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PROMPT = "Once upon a time, a small turtle"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check_hashes(folder: Path) -> dict:
    want = json.loads((REPO / "benchmarks/results/release_files.json").read_text("utf-8"))["files"]
    want = {n: f["sha256"] for n, f in want.items()}
    want["README.md"] = sha256((REPO / "MODEL_CARD.md").read_bytes().replace(b"\r\n", b"\n"))
    bad = [n for n, h in want.items()
           if not (folder / n).is_file() or sha256((folder / n).read_bytes()) != h]  # fmt: skip
    return {"n_files": len(want), "mismatches": bad, "pass": not bad}


def check_transformers(folder: Path) -> dict:
    import torch
    import transformers

    tok = transformers.AutoTokenizer.from_pretrained(folder)
    model = transformers.LlamaForCausalLM.from_pretrained(folder)
    inputs = tok(PROMPT, return_tensors="pt")
    torch.manual_seed(0)
    out = model.generate(**inputs, max_new_tokens=80, do_sample=True, temperature=0.8, top_k=40,
                         top_p=0.95)  # fmt: skip
    text = tok.decode(out[0], skip_special_tokens=True)
    return {"torch": torch.__version__, "transformers": transformers.__version__, "text": text,
            "pass": text.startswith(PROMPT) and len(text) > len(PROMPT) + 40}  # fmt: skip


def check_llamacpp(folder: Path) -> dict:
    exe = REPO / "build/llamacpp/bin/llama-completion"
    cmd = [exe, "-m", folder / "gguf/edgelm-100m-q8_0.gguf", "-p", PROMPT, "-n", "80",
           "--temp", "0.8", "--top-k", "40", "--top-p", "0.95", "--seed", "0"]  # fmt: skip
    env = {"LD_LIBRARY_PATH": str(exe.parent)}
    run = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, timeout=120,
                         stdin=subprocess.DEVNULL, env=env)  # fmt: skip
    text = run.stdout.strip()
    ok = run.returncode == 0 and PROMPT in text and len(text) > len(PROMPT) + 40
    return {"tool": "llama-completion b13683", "returncode": run.returncode, "text": text,
            "stderr_tail": "" if ok else run.stderr[-600:], "pass": ok}  # fmt: skip


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("repo_id")
    p.add_argument("--out", type=Path, default=Path("/out"))
    p.add_argument("--local", type=Path, help="rehearse on a local folder instead of the Hub")
    a = p.parse_args(argv)
    res = {"repo_id": a.repo_id, "source": "local rehearsal" if a.local else "Hugging Face Hub"}
    if a.local:
        folder = a.local
    else:
        from huggingface_hub import HfApi, snapshot_download

        info = HfApi().model_info(a.repo_id)
        res |= {"revision": info.sha, "private": info.private}
        folder = Path(snapshot_download(a.repo_id, revision=info.sha))
    checks = {
        "sha256": check_hashes,
        "transformers": check_transformers,
        "llamacpp": check_llamacpp,
    }
    for name, check in checks.items():
        try:
            res[name] = check(folder)
        except Exception as e:  # report every check, not only the first failure
            res[name] = {"pass": False, "error": f"{type(e).__name__}: {e}"}
        print(f"{'PASS' if res[name]['pass'] else 'FAIL'}  {name}", flush=True)
        for k in ("text", "error", "stderr_tail"):
            if res[name].get(k):
                print(f"      {res[name][k]}")
    res["pass"] = all(res[n]["pass"] for n in checks)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "hub_check.json").write_text(json.dumps(res, indent=2) + "\n", "utf-8")
    print("ALL CHECKS PASSED" if res["pass"] else "SOME CHECKS FAILED")
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
