"""Perplexity and bits per byte (Phase 8).

Two protocols:

- **doc** (primary, :func:`doc_level_nll`): every story ``[BOS] story [EOS]`` is scored on its
  own. BOS is never a target; every other token, EOS included, is a target exactly once. A story
  longer than ``max_len`` inputs is scored with a sliding window that advances ``stride`` targets
  at a time, so each later target sees at least ``max_len - stride + 1`` tokens of context.
  PPL = exp(sum NLL / n_targets); BPB = sum NLL / ln 2 / sum UTF-8 bytes of the story text
  (BOS/EOS contribute no bytes, but the EOS NLL is in the numerator).
- **llamacpp** (secondary, :func:`llamacpp_protocol_ppl`): mirrors ``llama-perplexity`` at the
  pinned llama.cpp tag (see the function's docstring for the mirrored lines).

Right padding needs no attention mask: attention is causal, so a real position never sees the
padding after it, and padded positions are ignored targets.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from edgelm.model.transformer import IGNORE_INDEX
from edgelm.tokenizer.special_tokens import BOS_ID, PAD_ID

LN2 = math.log(2.0)


# --------------------------------------------------------------------------- byte accounting


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2's byte -> printable-character map, used by the ByteLevel pre-tokenizer/decoder."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs), strict=True))


def token_byte_lengths(tokenizer) -> np.ndarray:
    """UTF-8 bytes each token id decodes to (int64, length = vocab size); special tokens are 0.

    Exact for the project's byte-level BPE: each character of a vocab string stands for one byte.
    """
    char_to_byte = {c: b for b, c in bytes_to_unicode().items()}
    vocab = tokenizer.get_vocab(with_added_tokens=True)
    specials = {t.content for t in tokenizer.get_added_tokens_decoder().values() if t.special}
    out = np.zeros(tokenizer.get_vocab_size(with_added_tokens=True), dtype=np.int64)
    for tok, idx in vocab.items():
        if tok in specials:
            continue
        missing = [c for c in tok if c not in char_to_byte]
        if missing:
            raise ValueError(f"token {tok!r} (id {idx}) is not a byte-level token")
        out[idx] = len(tok)
    return out


def doc_text_bytes(tokens: np.ndarray, offsets: np.ndarray, byte_lens: np.ndarray) -> np.ndarray:
    """UTF-8 byte count of each document's story text (sum of its tokens' byte lengths)."""
    if len(offsets) == 0:
        return np.zeros(0, dtype=np.int64)
    per_token = byte_lens[np.asarray(tokens, dtype=np.int64)]
    return np.add.reduceat(per_token, np.asarray(offsets, dtype=np.int64)).astype(np.int64)


# --------------------------------------------------------------------------- windows


def doc_windows(n_tokens: int, max_len: int, stride: int) -> list[tuple[int, int, int]]:
    """Scoring windows ``(begin, end, first)`` for one document of ``n_tokens`` tokens.

    A window feeds inputs ``t[begin:end]`` and predicts ``t[begin+1:end+1]``; it scores the
    targets at absolute positions ``first..end``. Together the windows score positions
    ``1..n_tokens-1`` exactly once (position 0 is BOS and is never a target).
    """
    if n_tokens < 2:
        raise ValueError("a document needs at least 2 tokens ([BOS] ... [EOS])")
    if not 0 < stride <= max_len:
        raise ValueError("need 0 < stride <= max_len")
    last = n_tokens - 1
    end = min(max_len, last)
    windows = [(0, end, 1)]
    while end < last:
        new_end = min(end + stride, last)
        windows.append((max(0, new_end - max_len), new_end, end + 1))
        end = new_end
    return windows


def _autocast(device: torch.device, amp: str):
    return torch.autocast(
        device_type=device.type,
        dtype=torch.float16,
        enabled=amp == "fp16" and device.type == "cuda",
    )


def _token_nll(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Per-position NLL in FP32 (0 where the target is ignored), shaped like ``targets``."""
    v = logits.shape[-1]
    nll = F.cross_entropy(
        logits.float().reshape(-1, v),
        targets.reshape(-1),
        ignore_index=IGNORE_INDEX,
        reduction="none",
    )
    return nll.view(targets.shape)


# --------------------------------------------------------------------------- doc protocol


@torch.no_grad()
def doc_level_nll(
    model: torch.nn.Module,
    tokens: np.ndarray,
    offsets: np.ndarray,
    doc_text_bytes: np.ndarray,
    max_len: int = 512,
    stride: int = 256,
    batch_size: int = 32,
    device: torch.device | str = "cpu",
    amp: str = "fp32",
    collect_positions: bool = False,
) -> dict:
    """Doc-protocol NLL over every document of a split (see the module docstring).

    Returns ``nll_sum``, ``n_targets``, ``n_bytes``, ``ppl``, ``bpb``, ``per_doc_nll`` (sum per
    doc, float64) and ``per_doc_targets``. With ``collect_positions`` it also returns
    ``position_nll_sum`` / ``position_count`` (length ``max_len``) from each document's first
    window: entry ``j`` is the loss of predicting token ``j+1`` from tokens ``0..j``.
    """
    device = torch.device(device)
    offsets = np.asarray(offsets, dtype=np.int64)
    n_docs = len(offsets)
    if len(doc_text_bytes) != n_docs:
        raise ValueError("doc_text_bytes must have one entry per document")
    ends = np.append(offsets[1:], len(tokens))
    items = []  # (doc, doc_start, begin, end, first)
    for d in range(n_docs):
        start, n = int(offsets[d]), int(ends[d] - offsets[d])
        for b, e, s in doc_windows(n, max_len, stride):
            items.append((d, start, b, e, s))
    # Longest windows first (less padding); ties keep document order, so the order is fixed.
    order = sorted(range(len(items)), key=lambda i: (items[i][2] - items[i][3], i))

    per_doc_nll = np.zeros(n_docs, dtype=np.float64)
    per_doc_targets = np.zeros(n_docs, dtype=np.int64)
    pos_sum = np.zeros(max_len, dtype=np.float64)
    pos_cnt = np.zeros(max_len, dtype=np.int64)
    model.eval()
    for i0 in range(0, len(order), batch_size):
        batch = [items[i] for i in order[i0 : i0 + batch_size]]
        width = max(e - b for _, _, b, e, _ in batch)
        x = np.full((len(batch), width), PAD_ID, dtype=np.int64)
        y = np.full((len(batch), width), IGNORE_INDEX, dtype=np.int64)
        for r, (_, start, b, e, s) in enumerate(batch):
            seq = np.asarray(tokens[start + b : start + e + 1], dtype=np.int64)
            x[r, : e - b] = seq[:-1]
            tgt = seq[1:].copy()
            tgt[: s - b - 1] = IGNORE_INDEX  # targets before ``first`` belong to earlier windows
            y[r, : e - b] = tgt
        xt = torch.from_numpy(x).to(device)
        yt = torch.from_numpy(y).to(device)
        with _autocast(device, amp):
            logits, _ = model(xt)
        nll = _token_nll(logits, yt).double().cpu().numpy()
        valid = y != IGNORE_INDEX
        for r, (d, _, b, _, _) in enumerate(batch):
            per_doc_nll[d] += nll[r][valid[r]].sum()
            per_doc_targets[d] += int(valid[r].sum())
            if collect_positions and b == 0:
                m = valid[r]
                pos_sum[: len(m)][m] += nll[r][m]
                pos_cnt[: len(m)][m] += 1

    nll_sum = float(per_doc_nll.sum())
    n_targets = int(per_doc_targets.sum())
    n_bytes = int(np.asarray(doc_text_bytes, dtype=np.int64).sum())
    expected = int((ends - offsets - 1).sum())
    if n_targets != expected:
        raise AssertionError(f"scored {n_targets} targets, expected {expected}")
    out = {
        "nll_sum": nll_sum,
        "n_targets": n_targets,
        "n_bytes": n_bytes,
        "n_docs": n_docs,
        "n_windows": len(items),
        "ppl": math.exp(nll_sum / n_targets),
        "nll_per_token": nll_sum / n_targets,
        "bpb": nll_sum / LN2 / n_bytes if n_bytes else float("nan"),
        "per_doc_nll": per_doc_nll,
        "per_doc_targets": per_doc_targets,
    }
    if collect_positions:
        out["position_nll_sum"] = pos_sum
        out["position_count"] = pos_cnt
    return out


def position_means(nll_sum: np.ndarray, count: np.ndarray) -> np.ndarray:
    """Mean loss per position; NaN where no document reaches that position."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, nll_sum / np.maximum(count, 1), np.nan)


def per_position_loss(
    model: torch.nn.Module,
    tokens: np.ndarray,
    offsets: np.ndarray,
    max_len: int = 512,
    batch_size: int = 32,
    device: torch.device | str = "cpu",
    amp: str = "fp32",
) -> np.ndarray:
    """Mean loss at each input position ``0..max_len-1`` over the documents' first windows."""
    r = doc_level_nll(
        model,
        tokens,
        offsets,
        np.zeros(len(offsets), dtype=np.int64),
        max_len=max_len,
        stride=max_len,
        batch_size=batch_size,
        device=device,
        amp=amp,
        collect_positions=True,
    )
    return position_means(r["position_nll_sum"], r["position_count"])


def worst_docs(per_doc_nll: np.ndarray, per_doc_targets: np.ndarray, k: int = 20) -> list[dict]:
    """The ``k`` documents with the highest per-token NLL (ties broken by document index)."""
    per_tok = per_doc_nll / np.maximum(per_doc_targets, 1)
    order = sorted(range(len(per_tok)), key=lambda i: (-per_tok[i], i))[:k]
    return [
        {
            "doc": int(i),
            "nll_per_token": float(per_tok[i]),
            "n_targets": int(per_doc_targets[i]),
        }
        for i in order
    ]


# --------------------------------------------------------------------------- llama.cpp protocol


@torch.no_grad()
def llamacpp_protocol_ppl(
    model: torch.nn.Module,
    token_ids: np.ndarray,
    n_ctx: int = 512,
    device: torch.device | str = "cpu",
    batch_size: int = 8,
    add_bos: bool = True,
    bos_id: int = BOS_ID,
    amp: str = "fp32",
) -> dict:
    """PPL as ``llama-perplexity`` computes it (default mode, ``--ppl-stride`` 0).

    Mirrors ``third_party/llama.cpp/tools/perplexity/perplexity.cpp`` at tag b13683, function
    ``perplexity()`` (lines 442-654):

    - L473: the whole file is tokenized once with special tokens, so a single BOS leads it when
      the vocab's ``add_bos`` is set (pass the ids with that BOS already in place).
    - L478-483: fewer than ``2 * n_ctx`` tokens is an error.
    - L491: ``n_chunk = n_tokens / n_ctx`` (integer division); the tail is never scored.
    - L543-544, L560-579: chunk ``i`` is ``tokens[i*n_ctx : (i+1)*n_ctx]``, and with ``add_bos``
      its first token is replaced by BOS (the original token is restored for scoring).
    - L540, L573, L610-622: ``first = n_ctx / 2``; logits at positions ``first .. n_ctx-2`` score
      the next token (``process_logits`` L126 uses ``tokens[i+1]``), so each chunk contributes
      ``n_ctx - first - 1`` targets.
    - L60-70, L641-643: NLL = -log_softmax(logits)[target] accumulated in double;
      PPL = exp(mean NLL).
    """
    device = torch.device(device)
    token_ids = np.asarray(token_ids, dtype=np.int64)
    n = len(token_ids)
    if n < 2 * n_ctx:
        raise ValueError(f"need at least {2 * n_ctx} tokens for n_ctx={n_ctx}, got {n}")
    n_chunk = n // n_ctx
    first = n_ctx // 2
    nll_sum = 0.0
    count = 0
    model.eval()
    for c0 in range(0, n_chunk, batch_size):
        chunks = range(c0, min(c0 + batch_size, n_chunk))
        x = np.stack([token_ids[c * n_ctx : (c + 1) * n_ctx] for c in chunks]).copy()
        y = np.full_like(x, IGNORE_INDEX)
        y[:, first : n_ctx - 1] = x[:, first + 1 : n_ctx]  # targets are the original tokens
        if add_bos:
            x[:, 0] = bos_id
        with _autocast(device, amp):
            logits, _ = model(torch.from_numpy(x).to(device))
        nll = _token_nll(logits, torch.from_numpy(y).to(device)).double()
        nll_sum += float(nll.sum().cpu())
        count += len(chunks) * (n_ctx - first - 1)
    return {
        "ppl": math.exp(nll_sum / count),
        "nll_per_token": nll_sum / count,
        "n_scored": count,
        "n_chunks": n_chunk,
        "n_tokens": n,
        "n_ctx": n_ctx,
        "first": first,
        "add_bos": add_bos,
    }


# --------------------------------------------------------------------------- HF baseline


@torch.no_grad()
def hf_causal_lm_bpb(
    model,
    tokenizer,
    texts: Sequence[str],
    batch_size: int = 16,
    device: torch.device | str = "cpu",
    max_len: int | None = None,
) -> dict:
    """BPB of a Hugging Face causal LM on ``texts`` with its own tokenizer (baseline only).

    Each text is scored as ``[bos] text [eos]`` with targets ``text + eos``, the same accounting
    as the doc protocol (``bos`` falls back to ``eos`` when the tokenizer has no BOS, as for the
    GPT-Neo TinyStories models). Bytes are the UTF-8 bytes of the text.
    """
    device = torch.device(device)
    eos = tokenizer.eos_token_id
    bos = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else eos
    seqs = [[bos, *tokenizer(t, add_special_tokens=False)["input_ids"], eos] for t in texts]
    if max_len is not None and max(len(s) for s in seqs) - 1 > max_len:
        raise ValueError("a text is longer than the baseline model's context")
    order = sorted(range(len(seqs)), key=lambda i: (-len(seqs[i]), i))
    nll_sum, n_targets = 0.0, 0
    model.eval()
    for i0 in range(0, len(order), batch_size):
        batch = [seqs[i] for i in order[i0 : i0 + batch_size]]
        width = max(len(s) for s in batch) - 1
        x = np.full((len(batch), width), eos, dtype=np.int64)
        y = np.full((len(batch), width), IGNORE_INDEX, dtype=np.int64)
        mask = np.zeros((len(batch), width), dtype=np.int64)
        for r, s in enumerate(batch):
            x[r, : len(s) - 1] = s[:-1]
            y[r, : len(s) - 1] = s[1:]
            mask[r, : len(s) - 1] = 1
        out = model(
            input_ids=torch.from_numpy(x).to(device),
            attention_mask=torch.from_numpy(mask).to(device),
        )
        logits = out.logits if hasattr(out, "logits") else out[0]
        nll_sum += float(_token_nll(logits, torch.from_numpy(y).to(device)).double().sum().cpu())
        n_targets += int((y != IGNORE_INDEX).sum())
    n_bytes = sum(len(t.encode("utf-8")) for t in texts)
    return {
        "bpb": nll_sum / LN2 / n_bytes,
        "nll_per_token": nll_sum / n_targets,
        "n_targets": n_targets,
        "n_bytes": n_bytes,
        "n_texts": len(texts),
    }
