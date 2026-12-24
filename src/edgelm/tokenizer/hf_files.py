"""Write HF ``transformers``-loadable tokenizer files."""

from __future__ import annotations

import json
from pathlib import Path

from tokenizers import Tokenizer

from edgelm.tokenizer.special_tokens import BOS, EOS, PAD


def _write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_hf_tokenizer_files(
    tok: Tokenizer, out_dir: Path, model_max_length: int = 512
) -> dict[str, Path]:
    """Write tokenizer.json, tokenizer_config.json and special_tokens_map.json to ``out_dir``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "tokenizer": out_dir / "tokenizer.json",
        "config": out_dir / "tokenizer_config.json",
        "special_tokens_map": out_dir / "special_tokens_map.json",
    }
    tok.save(str(paths["tokenizer"]), pretty=True)
    _write_json(
        paths["config"],
        {
            "tokenizer_class": "PreTrainedTokenizerFast",
            "bos_token": BOS,
            "eos_token": EOS,
            "pad_token": PAD,
            "add_bos_token": True,
            "add_eos_token": False,
            "model_max_length": model_max_length,
            "clean_up_tokenization_spaces": False,
        },
    )
    _write_json(paths["special_tokens_map"], {"bos_token": BOS, "eos_token": EOS, "pad_token": PAD})
    return paths


def autotokenizer_parity(tok_dir: Path, texts: list[str]) -> dict:
    """Compare ``transformers.AutoTokenizer`` ids with ``tokenizers`` ids on ``texts``.

    Returns ``{"n_checked", "n_mismatch", "first_mismatch"}``. Needs ``transformers``.
    """
    from transformers import AutoTokenizer

    hf = AutoTokenizer.from_pretrained(str(tok_dir))
    tok = Tokenizer.from_file(str(Path(tok_dir) / "tokenizer.json"))
    mismatches = 0
    first = None
    for text in texts:
        a = hf(text)["input_ids"]
        b = tok.encode(text).ids
        if a != b:
            mismatches += 1
            if first is None:
                first = {"text": text[:200], "hf": a[:20], "tokenizers": b[:20]}
    return {"n_checked": len(texts), "n_mismatch": mismatches, "first_mismatch": first}
