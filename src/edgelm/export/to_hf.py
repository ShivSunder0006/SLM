"""Export an EdgeLM checkpoint to a Hugging Face Llama directory (Phase 9, step 2).

The directory holds ``config.json`` (from ``to_llama_config``), ``model.safetensors`` (FP32 by
default, HF key names, no ``lm_head.weight`` when the embeddings are tied), the tokenizer files
and ``generation_config.json``. ``verify_hf_export`` loads it with ``transformers`` and compares
logits with EdgeLM (P9-AC1: max |Δ| ≤ 1e-4 in FP32).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

from edgelm.export.hf_config import to_llama_config
from edgelm.model.transformer import EdgeLMForCausalLM
from edgelm.model.weights_io import load_weights
from edgelm.tokenizer.special_tokens import BOS_ID, EOS_ID, PAD_ID
from edgelm.training.checkpoint import CONFIG_FILE, MODEL_FILE
from edgelm.utils.config import load_config

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
TIED_KEY = "lm_head.weight"
HF_PARITY_TOL = 1e-4
DTYPES = {"float32": torch.float32, "float16": torch.float16}


def load_edgelm(ckpt_path: str | Path) -> EdgeLMForCausalLM:
    ckpt = Path(ckpt_path)
    cfg = load_config(ckpt / CONFIG_FILE)
    model = EdgeLMForCausalLM(cfg.model)
    load_weights(model, ckpt / MODEL_FILE)
    return model.eval()


def export_hf(
    ckpt_path: str | Path, tokenizer_dir: str | Path, out_dir: str | Path, dtype: str = "float32"
) -> Path:
    ckpt, out = Path(ckpt_path), Path(out_dir)
    cfg = load_config(ckpt / CONFIG_FILE)
    model = load_edgelm(ckpt)
    out.mkdir(parents=True, exist_ok=True)

    hf_cfg = to_llama_config(cfg.model)
    hf_cfg.architectures = ["LlamaForCausalLM"]
    hf_cfg.save_pretrained(out)

    sd = {
        k: v.detach().to(DTYPES[dtype]).contiguous().clone() for k, v in model.state_dict().items()
    }
    if cfg.model.tie_embeddings:
        sd.pop(TIED_KEY, None)
    save_file(sd, str(out / "model.safetensors"), metadata={"format": "pt"})

    for name in TOKENIZER_FILES:
        src = Path(tokenizer_dir) / name
        if not src.is_file():
            raise FileNotFoundError(f"tokenizer file missing: {src}")
        shutil.copyfile(src, out / name)

    gen = {
        "bos_token_id": BOS_ID,
        "eos_token_id": EOS_ID,
        "pad_token_id": PAD_ID,
        "max_length": cfg.model.max_seq_len,
    }
    (out / "generation_config.json").write_text(json.dumps(gen, indent=2) + "\n", encoding="utf-8")
    return out


@torch.no_grad()
def verify_hf_export(
    out_dir: str | Path, ckpt_path: str | Path, n_seqs: int = 4, seq_len: int = 64, seed: int = 0
) -> float:
    """Max |Δlogit| between ``transformers`` (FP32) on the export and EdgeLM (FP32)."""
    from transformers import LlamaForCausalLM

    ours = load_edgelm(ckpt_path).float()
    hf = LlamaForCausalLM.from_pretrained(str(out_dir), torch_dtype=torch.float32).eval()
    vocab = ours.config.vocab_size if hasattr(ours, "config") else hf.config.vocab_size
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, vocab, (n_seqs, seq_len), generator=g)
    ids[:, 0] = BOS_ID
    a, _ = ours(ids)
    b = hf(input_ids=ids).logits
    return float((a - b).abs().max())
