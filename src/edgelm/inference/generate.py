"""Reference autoregressive generation (no KV cache; recomputes the full context each step)."""

from __future__ import annotations

import torch

from edgelm.tokenizer.special_tokens import EOS_ID


def _filter_logits(logits: torch.Tensor, top_k: int | None, top_p: float | None) -> torch.Tensor:
    if top_k is not None and top_k > 0:
        k = min(top_k, logits.shape[-1])
        kth = torch.topk(logits, k, dim=-1).values[..., -1, None]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        cum = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
        remove = cum > top_p
        remove[..., 1:] = remove[..., :-1].clone()  # keep the token that crosses top_p
        remove[..., 0] = False  # always keep the most likely token
        mask = remove.scatter(-1, sorted_idx, remove)
        logits = logits.masked_fill(mask, float("-inf"))
    return logits


@torch.no_grad()
def generate(
    model,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    eos_id: int = EOS_ID,
    generator: torch.Generator | None = None,
    greedy: bool = False,
) -> torch.Tensor:
    """Extend ``input_ids`` ``[1, T]`` by up to ``max_new_tokens``; stops after emitting ``eos_id``.

    The context is truncated to the last ``model.config.max_seq_len`` tokens. Returns
    ``[1, T + n]`` (prompt plus generated tokens, including the EOS if one was produced).
    """
    if input_ids.dim() != 2 or input_ids.shape[0] != 1:
        raise ValueError("generate expects input_ids shaped [1, T]")
    if not greedy and temperature <= 0:
        raise ValueError("temperature must be > 0 when sampling (use greedy=True instead)")
    max_ctx = model.config.max_seq_len
    ids = input_ids
    for _ in range(max_new_tokens):
        logits, _ = model(ids[:, -max_ctx:])
        last = logits[:, -1, :].float()
        if greedy:
            next_id = last.argmax(dim=-1, keepdim=True)
        else:
            probs = _filter_logits(last / temperature, top_k, top_p).softmax(dim=-1)
            next_id = torch.multinomial(probs, 1, generator=generator)
        ids = torch.cat([ids, next_id.to(ids.dtype)], dim=1)
        if int(next_id) == eos_id:
            break
    return ids
