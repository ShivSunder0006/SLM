"""safetensors save/load. Tied models drop ``lm_head.weight`` on save and re-tie on load."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import load_file, save_file

from edgelm.model.transformer import EdgeLMForCausalLM

LM_HEAD = "lm_head.weight"


def _config_json(model: EdgeLMForCausalLM) -> str:
    return json.dumps(dataclasses.asdict(model.config), sort_keys=True)


def save_weights(model: EdgeLMForCausalLM, path: str | Path) -> None:
    """Write the state dict as safetensors (CPU, contiguous) with the model config as metadata."""
    state = {k: v.detach().to("cpu").contiguous() for k, v in model.state_dict().items()}
    if model.is_tied:
        del state[LM_HEAD]  # safetensors refuses shared tensors; re-tied on load
    save_file(state, str(path), metadata={"format": "pt", "edgelm_config": _config_json(model)})


def read_metadata(path: str | Path) -> dict[str, str]:
    with safe_open(str(path), framework="pt") as f:
        return dict(f.metadata() or {})


def load_weights(model: EdgeLMForCausalLM, path: str | Path, strict: bool = True) -> None:
    """Load safetensors into ``model`` in place. With ``strict`` the stored config must match."""
    if strict:
        stored = read_metadata(path).get("edgelm_config")
        if stored is not None and json.loads(stored) != json.loads(_config_json(model)):
            raise ValueError(
                f"weights were saved with config {stored}, model has {_config_json(model)}"
            )
    state = load_file(str(path))
    if model.is_tied and LM_HEAD in state:
        raise ValueError("tied model, but the file contains a separate lm_head.weight")
    missing, unexpected = model.load_state_dict(state, strict=False)
    allowed_missing = {LM_HEAD} if model.is_tied else set()
    if strict and (set(missing) - allowed_missing or unexpected):
        raise RuntimeError(f"state dict mismatch: missing={missing}, unexpected={unexpected}")
    if model.config.tie_embeddings and not model.is_tied:
        raise RuntimeError("embedding tie was lost while loading")
