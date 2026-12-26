"""Fixtures for the Phase 8 evaluation tests: a real BPE tokenizer, shards, prompts, checkpoint.

Everything is synthetic and local: stories from ``synthetic.make_story``, a byte-level BPE
tokenizer trained on the train stories (vocab 400), val/test shards in the Phase 2 layout plus
``test.txt``, a prompts file (handwritten + val first sentences) and a tiny random checkpoint.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import yaml
from synthetic import make_story

from edgelm.data.shards import encode_stories, write_shard
from edgelm.tokenizer.hf_files import write_hf_tokenizer_files
from edgelm.tokenizer.train_tokenizer import train_bpe

VOCAB = 400
CTX = 64


def make_eval_data(root: Path, n_train: int = 300, n_val: int = 30, n_test: int = 24) -> Path:
    """Tokenizer + val/test shards + test.txt + meta.json under ``root/data``."""
    rng = random.Random(7)
    stories = {
        s: [make_story(rng) for _ in range(n)]
        for s, n in (("train", n_train), ("val", n_val), ("test", n_test))
    }
    out = root / "data"
    tok = train_bpe(stories["train"], VOCAB, 2)
    write_hf_tokenizer_files(tok, out / "tokenizer")
    splits = {}
    for split in ("val", "test"):
        info = write_shard(encode_stories(tok, stories[split]), out / f"{split}.bin", VOCAB)
        splits[split] = {"n_tokens": info.n_tokens, "n_docs": info.n_docs}
    (out / "test.txt").write_text("\n\n".join(stories["test"]), encoding="utf-8")
    (out / "meta.json").write_text(json.dumps({"synthetic": True, "splits": splits}), "utf-8")
    (out / "stories.json").write_text(json.dumps(stories), encoding="utf-8")
    return out


def make_prompts(data_dir: Path, path: Path, n_hand: int = 3, n_val: int = 3) -> Path:
    """Handwritten prompts plus the first sentences of the first val stories."""
    stories = json.loads((data_dir / "stories.json").read_text(encoding="utf-8"))
    rows = [
        {"id": f"h{i:02d}", "source": "handwritten", "prompt": f"Zeta {i} went to the moon."}
        for i in range(1, n_hand + 1)
    ]
    for i, story in enumerate(stories["val"][:n_val], 1):
        first = story.split(". ")[0].split("\n")[0]
        rows.append({"id": f"v{i:02d}", "source": "val", "prompt": first})
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def make_checkpoint(root: Path, base_cfg: dict, step: int = 10, seed: int = 0) -> Path:
    """A tiny random model saved as a complete ``step_<N>`` checkpoint under ``root``."""
    import torch

    from edgelm.model.transformer import EdgeLMForCausalLM
    from edgelm.model.weights_io import save_weights
    from edgelm.training.checkpoint import _write_complete
    from edgelm.utils.config import load_config

    cfg = json.loads(json.dumps(base_cfg))
    cfg["model"].update(
        vocab_size=VOCAB,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        ffn_dim=128,
        max_seq_len=CTX,
    )
    cfg["data"]["seq_len"] = CTX
    d = root / f"step_{step}"
    d.mkdir(parents=True)
    (d / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    exp = load_config(d / "config.yaml")
    torch.manual_seed(seed)
    model = EdgeLMForCausalLM(exp.model)
    with torch.no_grad():  # spread the weights so outputs are not near-uniform
        for name, p in model.named_parameters():
            if "norm" not in name:
                p.normal_(0.0, 0.2)
    save_weights(model, d / "model.safetensors")
    (d / "meta.json").write_text(json.dumps({"step": step, "tokens_seen": step * 1000}), "utf-8")
    _write_complete(d, step)
    return d


def docs_to_arrays(docs: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    lens = [len(d) for d in docs]
    offsets = np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64)
    return np.concatenate([np.asarray(d, dtype=np.int64) for d in docs]), offsets
