"""Corpus statistics and the data card.

Definitions (also printed in the data card):
- Per-story token length counts the full document, BOS and EOS included.
- Characters per token = story characters / story tokens, BOS and EOS excluded.
- Unigram entropy = -sum p log p (nats) over all train tokens, BOS and EOS included. It is the
  loss of the best context-free predictor, the pilot's sanity bound.
"""

from __future__ import annotations

import numpy as np

from edgelm.data.shards import doc_lengths, token_counts

PERCENTILES = (50, 90, 95, 99)


def length_percentiles(
    offsets: np.ndarray, n_tokens: int, qs: tuple[int, ...] = PERCENTILES
) -> dict[str, int]:
    """Per-document token-length percentiles (nearest-rank, so values are real lengths)."""
    if len(offsets) == 0:
        return {f"p{q}": 0 for q in qs}
    lengths = doc_lengths(offsets, n_tokens)
    return {f"p{q}": int(np.percentile(lengths, q, method="nearest")) for q in qs}


def chars_per_token(n_chars: int, n_content_tokens: int) -> float:
    return float(n_chars) / float(n_content_tokens) if n_content_tokens else 0.0


def unigram_entropy(tokens: np.ndarray, vocab_size: int) -> float:
    """Unigram entropy of ``tokens`` in nats."""
    counts = token_counts(tokens, vocab_size)
    total = counts.sum()
    if total == 0:
        return 0.0
    p = counts[counts > 0] / total
    return float(-(p * np.log(p)).sum())


# --------------------------------------------------------------------------- data card

_TM = "[TO MEASURE]"


def _fmt(x) -> str:
    if x is None:
        return _TM
    if isinstance(x, float):
        return f"{x:.4f}"
    if isinstance(x, int):
        return f"{x:,}"
    return str(x)


def render_data_card(meta: dict | None) -> str:
    """Markdown data card. With ``meta=None`` every measured value is ``[TO MEASURE]``."""
    m = meta or {}
    src = m.get("source", {})
    fc = m.get("filter_counts", {})
    splits = m.get("splits", {})
    stats = m.get("stats", {})
    cont = m.get("contamination", {})
    tok = m.get("tokenizer", {})
    sample = m.get("sample_frac")

    lines = [
        "# Data card: EdgeLM TinyStories shards (`edgelm-tinystories-v1`)",
        "",
        "Rendered by `edgelm.data.stats.render_data_card` from `meta.json`. Don't edit the",
        "measured values by hand; re-run `scripts/prepare_data.py --data-card docs/data_card.md`.",
        "",
    ]
    if meta is None:
        lines += [
            "> **Not measured yet.** These values come from the full run in the Kaggle CPU",
            "> notebook (`notebooks/kaggle/00_data_prep_cpu.ipynb`).",
            "",
        ]
    elif sample is not None:
        lines += [
            f"> **Development subsample:** sample_frac = {sample}. These numbers describe the",
            "> subsample, not the full dataset.",
            "",
        ]

    files = src.get("files_sha256", {})
    lines += [
        "## Source",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| Dataset | `{src.get('hf_repo', 'roneneldan/TinyStories')}` (HF Hub) |",
        "| License | CDLA-Sharing-1.0 (HF dataset card) |",
        f"| Revision | `{src.get('revision', 'see configs/data_tinystories.yaml')}` |",
    ]
    for name, sha in sorted(files.items()):
        lines.append(f"| `{name}` SHA-256 | `{sha}` |")
    lines += [
        "",
        "Both files are pooled before splitting, because the official valid split overlaps train.",
        "",
        "## Pipeline",
        "",
        "1. Parse on `<|endoftext|>` delimiters.",
        "2. Normalize: fix mojibake, NFC, curly quotes/dashes/ellipses to ASCII, collapse spaces,",
        "   keep single `\\n` paragraph breaks, strip.",
        "3. Filter: drop stories under `min_chars` characters and over the `max_chars_quantile`",
        "   character length; drop stories with characters outside printable ASCII + `\\n`.",
        "4. Exact dedup on SHA-1 of the lowercased, whitespace-collapsed story (first kept).",
        "5. Split by `int(key[:8], 16) % 10000`: < 50 test, < 100 val, else train.",
        "6. Contamination: drop val/test stories whose word 13-gram coverage by train is >= 0.8.",
        "7. Tokenizer: byte-level BPE trained on a 25% key-bucket sample of **train only**.",
        "8. Shards: train shuffled with `np.random.default_rng(shuffle_seed)`;",
        "   val/test in key order.",
        "",
        "## Stories per stage",
        "",
        "| Stage | Stories |",
        "|---|---|",
    ]
    for label, key in (
        ("Raw stories parsed", "raw"),
        ("After dev subsample", "after_sample"),
        (
            f"Dropped: shorter than min_chars ({m.get('config', {}).get('min_chars', 50)})",
            "drop_short",
        ),
        ("Dropped: longer than max_chars", "drop_long"),
        ("Dropped: disallowed characters", "drop_charset"),
        ("Dropped: exact duplicates", "drop_duplicate"),
        ("Dropped: contaminated eval stories", "drop_contaminated"),
        ("Final stories", "final"),
    ):
        if key == "after_sample" and meta is not None and sample is None:
            continue
        lines.append(f"| {label} | {_fmt(fc.get(key))} |")
    lines += [
        "",
        f"max_chars (the `max_chars_quantile` character length): {_fmt(m.get('max_chars'))}",
        "",
        "## Splits",
        "",
        "| Split | Documents | Tokens | p50 | p90 | p95 | p99 |",
        "|---|---|---|---|---|---|---|",
    ]
    for split in ("train", "val", "test"):
        s = splits.get(split, {})
        pct = stats.get("length_percentiles", {}).get(split, {})
        lines.append(
            f"| {split} | {_fmt(s.get('n_docs'))} | {_fmt(s.get('n_tokens'))} | "
            + " | ".join(_fmt(pct.get(f"p{q}")) for q in PERCENTILES)
            + " |"
        )
    lines += [
        "",
        "Token lengths are per document, BOS and EOS included.",
        "",
        "## Token statistics",
        "",
        "| Statistic | Value |",
        "|---|---|",
        f"| Vocabulary size | {_fmt(m.get('vocab_size'))} |",
        "| Characters per token (train, BOS/EOS excluded) | "
        f"{_fmt(stats.get('chars_per_token'))} |",
        "| Unigram entropy of train tokens (nats) | "
        f"{_fmt(stats.get('train_unigram_entropy_nats'))} |",
        f"| Tokenizer training stories (train only) | {_fmt(tok.get('n_training_stories'))} |",
        f"| `tokenizer.json` SHA-256 | `{tok.get('sha256', _TM)}` |",
        f"| Round-trip check (val stories, mismatches) | "
        f"{_fmt(m.get('roundtrip_check', {}).get('n_checked'))} checked, "
        f"{_fmt(m.get('roundtrip_check', {}).get('n_mismatch'))} mismatches |",
        "",
        "## Contamination (word 13-grams, train -> eval)",
        "",
        "TinyStories is formulaic, so high *partial* overlap is expected and descriptive. Stories",
        "at or above the threshold are dropped from val/test, never moved to train.",
        "",
        "| Split | Eval stories | Flagged (dropped) | Mean coverage |",
        "|---|---|---|---|",
    ]
    for split in ("val", "test"):
        c = cont.get(split, {})
        lines.append(
            f"| {split} | {_fmt(c.get('n_eval'))} | {_fmt(c.get('n_flagged'))} | "
            f"{_fmt(c.get('mean_coverage'))} |"
        )
    lines += ["", "Coverage histogram (val + test, before dropping):", ""]
    hist = cont.get("all", {}).get("histogram")
    lines += ["| Coverage | Stories |", "|---|---|"]
    for i in range(10):
        lo, hi = i / 10, (i + 1) / 10
        label = f"[{lo:.1f}, {hi:.1f}{']' if i == 9 else ')'}"
        lines.append(f"| {label} | {_fmt(hist[i]) if hist else _TM} |")
    lines += [
        "",
        "## Output files",
        "",
        "| File | Contents |",
        "|---|---|",
        "| `{split}.bin` | uint16 little-endian token ids, documents back to back |",
        "| `{split}_doc_offsets.npy` | int64 start offset of each document |",
        "| `meta.json` | counts, SHA-256s, source revision, seeds, thresholds, stats |",
        "| `contamination_report.json` | coverage reports per eval split |",
        "| `test.txt` | test stories joined by a blank line (for `llama-perplexity`) |",
        "| `tokenizer/` | `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json` |",
        "",
        "Each document is `[BOS] story [EOS]` with `<|bos|>`=0, `<|eos|>`=1 (`<|pad|>`=2 unused).",
        "",
        "## `meta.json` schema",
        "",
        "| Key | Meaning |",
        "|---|---|",
        "| `format_version` | Schema version (1) |",
        "| `source` | `hf_repo`, `revision`, `files_sha256` of the raw files |",
        "| `config` | The data-prep config used |",
        "| `sample_frac` | Dev subsample fraction, or null for the full run |",
        "| `vocab_size`, `dtype` | 8192, `uint16` |",
        "| `special_tokens` | Token strings and ids |",
        "| `tokenizer` | `source` (train split only), sample rule, `n_training_stories`, "
        "SHA-256s |",
        "| `seeds` | `shuffle_seed` |",
        "| `filter_counts`, `max_chars`, `charset_drop_top_chars` | Filter stage counts |",
        "| `splits` | Per split: files, `n_docs`, `n_tokens`, `n_chars`, SHA-256s, `order` |",
        "| `contamination` | Reports for `val`, `test`, `all` |",
        "| `roundtrip_check` | decode(encode(s)) == s on up to 10,000 val stories |",
        "| `stats` | Length percentiles, chars per token, train unigram entropy |",
        "| `test_txt` | `file`, `n_docs`, `sha256` |",
        "",
    ]
    return "\n".join(lines)
