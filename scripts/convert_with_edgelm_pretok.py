"""Run the pinned llama.cpp HF→GGUF converter with EdgeLM's pre-tokenizer mapped to "gpt-2".

    <converter venv>/bin/python scripts/convert_with_edgelm_pretok.py <hf_dir> \\
        --outtype f16 --outfile model-f16.gguf

At b13683 the hash→name table is ``TextModel.get_vocab_base_pre`` in
``third_party/llama.cpp/conversion/base.py``. It hashes the token ids of a fixed check string
with ``hashlib.sha256`` (imported into that module as ``sha256``) and raises
``NotImplementedError`` for an unknown hash. This wrapper never edits the submodule. It:

1. wraps the module's ``sha256`` name to record the hash the converter itself computes;
2. wraps ``get_vocab_base_pre``: if the original raises for an unknown hash and the recorded hash
   equals ``EDGELM_PRETOK_HASH``, it returns "gpt-2"; any other hash re-raises;
3. calls the converter's ``main()`` with the remaining arguments.

Why "gpt-2" (ADR-024): the tokenizer is byte-level BPE with the GPT-2 regex, no normalizer and
``ignore_merges`` false; Phase 9 step 5 proves it with 100% ``llama-tokenize`` parity.
``--print-hash`` prints the hash and exits (used once to pin ``EDGELM_PRETOK_HASH``).
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LLAMA = REPO / "third_party" / "llama.cpp"
# The converter's check-string hash for the EdgeLM tokenizer (sha 71c981…), measured with
# --print-hash on 2026-12-26 (ADR-024).
EDGELM_PRETOK_HASH = "9b8646b2081b39104b34bf7453eb7e658094329274084f5403bca8eee21c0b0b"
PRE_NAME = "gpt-2"


def install(expected: str = EDGELM_PRETOK_HASH) -> dict:
    """Patch the converter in memory; returns a dict that receives the computed hash."""
    sys.path.insert(0, str(LLAMA))
    sys.path.insert(0, str(LLAMA / "gguf-py"))
    import conversion.base as cb

    seen: dict = {}
    orig_sha, orig_pre = cb.sha256, cb.TextModel.get_vocab_base_pre

    class _Recorder:
        def __init__(self, data=b""):
            self._h = orig_sha(data)

        def hexdigest(self):
            seen["chkhsh"] = self._h.hexdigest()
            return seen["chkhsh"]

    def get_vocab_base_pre(self, tokenizer):
        cb.sha256 = _Recorder
        try:
            return orig_pre(self, tokenizer)
        except NotImplementedError:
            if seen.get("chkhsh") == expected:
                seen["pre"] = PRE_NAME
                print(f"edgelm pretok: chkhsh {expected} -> {PRE_NAME!r}", flush=True)
                return PRE_NAME
            raise
        finally:
            cb.sha256 = orig_sha

    cb.TextModel.get_vocab_base_pre = get_vocab_base_pre
    return seen


def print_hash(hf_dir: str) -> str:
    seen = install(expected="__never__")
    import conversion.base as cb
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(hf_dir)
    try:
        cb.TextModel.get_vocab_base_pre(None, tok)
    except NotImplementedError:
        pass
    print(seen["chkhsh"])
    return seen["chkhsh"]


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--print-hash" in argv:
        argv.remove("--print-hash")
        print_hash(argv[0])
        return
    expected = EDGELM_PRETOK_HASH
    if "--pretok-hash" in argv:  # only for Part A dry runs with the dev tokenizer
        i = argv.index("--pretok-hash")
        expected = argv[i + 1]
        del argv[i : i + 2]
        print(f"edgelm pretok: using --pretok-hash {expected} (not the pinned hash)", flush=True)
    if expected == "TO_PIN":
        raise SystemExit("EDGELM_PRETOK_HASH is not pinned yet: run with --print-hash first")
    install(expected)
    sys.path.insert(0, str(LLAMA))
    import convert_hf_to_gguf

    sys.argv = ["convert_hf_to_gguf.py", *argv]
    convert_hf_to_gguf.main()


if __name__ == "__main__":
    main()
