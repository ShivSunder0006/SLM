"""End-to-end data preparation (roadmap Phase 2). Deterministic: same inputs, same bytes.

download -> parse/normalize -> [dev subsample] -> filter (min/max length, charset) -> exact
dedup -> split -> contamination drop (eval only) -> tokenizer (train only) -> round-trip check
-> shards -> test.txt -> stats -> meta.json, contamination_report.json, data_card.md

Ordering never depends on input order beyond "first occurrence wins" in dedup: each split is
sorted by story key, then train is shuffled with ``np.random.default_rng(shuffle_seed)``.
No timestamps or absolute paths are written, so outputs are byte-identical across runs.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import numpy as np

from edgelm.data.clean import disallowed_chars, is_allowed_charset, iter_stories, normalize_story
from edgelm.data.contamination import compute_coverage, make_report
from edgelm.data.download import download_raw, sha256_file
from edgelm.data.shards import SPLITS, encode_stories, open_shard, write_shard
from edgelm.data.split import (
    DEV_SAMPLE_WINDOW,
    TOKENIZER_WINDOW,
    assign_split,
    in_sample,
    story_key,
)
from edgelm.data.stats import (
    chars_per_token,
    length_percentiles,
    render_data_card,
    unigram_entropy,
)
from edgelm.tokenizer.hf_files import write_hf_tokenizer_files
from edgelm.tokenizer.special_tokens import BOS, BOS_ID, EOS, EOS_ID, PAD, PAD_ID
from edgelm.tokenizer.train_tokenizer import train_bpe
from edgelm.utils.config import DataPrepConfig, to_dict

FORMAT_VERSION = 1
ROUNDTRIP_N = 10_000


class DataQualityError(RuntimeError):
    """Raised when a quality gate fails (charset drop rate, round-trip)."""


def _write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def prepare_data(
    cfg: DataPrepConfig,
    raw_dir: Path,
    out_dir: Path,
    sample_frac: float | None = None,
    workers: int = 4,
    download: bool = True,
    log: Callable[[str], None] = print,
) -> dict:
    """Run the full pipeline; returns the ``meta.json`` dict."""
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if sample_frac is not None and not 0 < sample_frac <= 1:
        raise ValueError("sample_frac must be in (0, 1]")

    # 1. Download (or use files already in raw_dir).
    if download:
        raw_sha = download_raw(cfg.hf_repo, list(cfg.files), cfg.revision, raw_dir)
    else:
        raw_sha = {name: sha256_file(raw_dir / name) for name in cfg.files}
    log(f"raw files: {raw_sha}")

    # 2-3. Parse, normalize, optional dev subsample.
    counts: dict[str, int] = {"raw": 0}
    texts: list[str] = []
    keys: list[str] = []
    for name in cfg.files:
        for raw in iter_stories(raw_dir / name):
            counts["raw"] += 1
            text = normalize_story(raw)
            key = story_key(text)
            if sample_frac is not None and not in_sample(key, sample_frac, DEV_SAMPLE_WINDOW):
                continue
            texts.append(text)
            keys.append(key)
    if sample_frac is not None:
        counts["after_sample"] = len(texts)
    log(f"parsed {counts['raw']} stories; kept {len(texts)} after sampling")

    # 4. Filters: min length, max length (quantile), charset.
    keep = [i for i, t in enumerate(texts) if len(t) >= cfg.min_chars]
    counts["drop_short"] = len(texts) - len(keep)
    if not keep:
        raise DataQualityError("no stories left after the min_chars filter")
    lengths = np.fromiter((len(texts[i]) for i in keep), dtype=np.int64, count=len(keep))
    max_chars = int(np.quantile(lengths, cfg.max_chars_quantile, method="higher"))
    keep2 = [i for i in keep if len(texts[i]) <= max_chars]
    counts["drop_long"] = len(keep) - len(keep2)

    bad_chars: Counter[str] = Counter()
    keep3: list[int] = []
    for i in keep2:
        if is_allowed_charset(texts[i]):
            keep3.append(i)
        else:
            bad_chars.update(disallowed_chars(texts[i]))
    counts["drop_charset"] = len(keep2) - len(keep3)
    top_bad = [[f"U+{ord(c):04X}", n] for c, n in bad_chars.most_common(20)]
    drop_frac = counts["drop_charset"] / max(1, len(keep2))
    log(
        f"filters: short={counts['drop_short']} long={counts['drop_long']} (max_chars={max_chars})"
        f" charset={counts['drop_charset']} ({drop_frac:.4%}); top chars {top_bad[:10]}"
    )
    if drop_frac > cfg.max_charset_drop_frac:
        raise DataQualityError(
            f"charset filter would drop {drop_frac:.2%} of stories "
            f"(> {cfg.max_charset_drop_frac:.2%}); most common disallowed chars: {top_bad}. "
            "Inspect them and extend the mapping in edgelm/data/clean.py."
        )

    # 5. Exact dedup (first occurrence wins).
    seen: set[str] = set()
    kept: list[int] = []
    for i in keep3:
        if keys[i] not in seen:
            seen.add(keys[i])
            kept.append(i)
    counts["drop_duplicate"] = len(keep3) - len(kept)
    del seen

    # 6. Split, then sort each split by key (input-order independent).
    by_split: dict[str, list[int]] = {s: [] for s in SPLITS}
    for i in kept:
        by_split[assign_split(keys[i], cfg.val_frac, cfg.test_frac)].append(i)
    for s in SPLITS:
        by_split[s].sort(key=lambda i: keys[i])
    log("split: " + ", ".join(f"{s}={len(v)}" for s, v in by_split.items()))

    # 7. Contamination: drop eval stories with coverage >= threshold (never moved to train).
    eval_idx = by_split["val"] + by_split["test"]
    coverage = compute_coverage(
        [texts[i] for i in eval_idx],
        (texts[i] for i in by_split["train"]),
        n=cfg.ngram_n,
        workers=workers,
    )
    n_val = len(by_split["val"])
    cov = {"val": coverage[:n_val], "test": coverage[n_val:], "all": coverage}
    contamination = {
        name: make_report(c, cfg.contamination_threshold).to_dict() for name, c in cov.items()
    }
    for s in ("val", "test"):
        by_split[s] = [
            i for i, c in zip(by_split[s], cov[s], strict=True) if c < cfg.contamination_threshold
        ]
    counts["drop_contaminated"] = contamination["all"]["n_flagged"]
    counts["final"] = sum(len(v) for v in by_split.values())
    log(f"contamination: flagged {counts['drop_contaminated']} of {len(eval_idx)} eval stories")

    split_keys = {s: {keys[i] for i in v} for s, v in by_split.items()}
    if (
        (split_keys["train"] & split_keys["val"])
        or (split_keys["train"] & split_keys["test"])
        or (split_keys["val"] & split_keys["test"])
    ):
        raise DataQualityError("a story key appears in more than one split")
    del split_keys

    # 8. Tokenizer on a key-bucket sample of TRAIN only.
    tok_idx = [
        i
        for i in by_split["train"]
        if in_sample(keys[i], cfg.tokenizer_sample_frac, TOKENIZER_WINDOW)
    ]
    log(f"training tokenizer on {len(tok_idx)} train stories")
    tok = train_bpe((texts[i] for i in tok_idx), cfg.vocab_size, cfg.tokenizer_min_frequency)
    if tok.get_vocab_size() != cfg.vocab_size:
        raise DataQualityError(
            f"tokenizer vocab is {tok.get_vocab_size()}, expected {cfg.vocab_size} "
            "(corpus too small for the requested vocabulary?)"
        )
    tok_dir = out_dir / "tokenizer"
    tok_paths = write_hf_tokenizer_files(tok, tok_dir, cfg.model_max_length)
    tok_files_sha = {p.name: sha256_file(p) for p in tok_paths.values()}

    # 9. Round-trip check on up to 10,000 val stories.
    rt = [texts[i] for i in by_split["val"][:ROUNDTRIP_N]]
    n_mismatch = sum(
        tok.decode(enc.ids) != s for s, enc in zip(rt, tok.encode_batch(rt), strict=True)
    )
    if n_mismatch:
        raise DataQualityError(f"decode(encode(s)) != s for {n_mismatch} of {len(rt)} val stories")

    # 10. Shards. Train shuffled with the seed; val/test in key order.
    rng = np.random.default_rng(cfg.shuffle_seed)
    order = {
        "train": [by_split["train"][j] for j in rng.permutation(len(by_split["train"]))],
        "val": by_split["val"],
        "test": by_split["test"],
    }
    splits_meta: dict[str, dict] = {}
    lengths_pct: dict[str, dict] = {}
    for s in SPLITS:
        path = out_dir / f"{s}.bin"
        info = write_shard(encode_stories(tok, (texts[i] for i in order[s])), path, cfg.vocab_size)
        n_chars = sum(len(texts[i]) for i in order[s])
        splits_meta[s] = {
            "file": path.name,
            "offsets_file": info.offsets_path.name,
            "n_docs": info.n_docs,
            "n_tokens": info.n_tokens,
            "n_chars": n_chars,
            "sha256": info.sha256,
            "offsets_sha256": info.offsets_sha256,
            "order": f"shuffled(np.random.default_rng({cfg.shuffle_seed}))"
            if s == "train"
            else "sorted by story key",
        }
        lengths_pct[s] = length_percentiles(np.load(info.offsets_path), info.n_tokens)
        log(f"wrote {s}: {info.n_docs} docs, {info.n_tokens} tokens")

    # 11. test.txt for llama-perplexity.
    test_txt = out_dir / "test.txt"
    test_txt.write_text("\n\n".join(texts[i] for i in order["test"]), encoding="utf-8")

    # 12. Stats.
    train = splits_meta["train"]
    stats = {
        "length_percentiles": lengths_pct,
        "chars_per_token": chars_per_token(
            train["n_chars"], train["n_tokens"] - 2 * train["n_docs"]
        ),
        "train_unigram_entropy_nats": unigram_entropy(
            open_shard(out_dir / "train.bin"), cfg.vocab_size
        ),
    }

    meta = {
        "format_version": FORMAT_VERSION,
        "source": {"hf_repo": cfg.hf_repo, "revision": cfg.revision, "files_sha256": raw_sha},
        "config": to_dict(cfg),
        "sample_frac": sample_frac,
        "vocab_size": cfg.vocab_size,
        "dtype": "uint16",
        "document_format": "[BOS] story [EOS]",
        "special_tokens": {
            "bos": {"token": BOS, "id": BOS_ID},
            "eos": {"token": EOS, "id": EOS_ID},
            "pad": {"token": PAD, "id": PAD_ID},
        },
        "tokenizer": {
            "source": "train split only",
            "sample_rule": f"train stories with int(key[8:16],16) % 10000 < "
            f"{cfg.tokenizer_sample_frac} * 10000, in key order",
            "n_training_stories": len(tok_idx),
            "dir": "tokenizer",
            "sha256": tok_files_sha["tokenizer.json"],
            "files_sha256": tok_files_sha,
        },
        "seeds": {"shuffle_seed": cfg.shuffle_seed},
        "filter_counts": counts,
        "max_chars": max_chars,
        "charset_drop_top_chars": top_bad,
        "splits": splits_meta,
        "contamination": contamination,
        "roundtrip_check": {"n_checked": len(rt), "n_mismatch": n_mismatch},
        "stats": stats,
        "test_txt": {
            "file": test_txt.name,
            "n_docs": len(order["test"]),
            "sha256": sha256_file(test_txt),
        },
    }
    meta = json.loads(json.dumps(meta))  # JSON-pure (tuples -> lists): returned == written
    _write_json(out_dir / "meta.json", meta)
    _write_json(out_dir / "contamination_report.json", contamination)
    (out_dir / "data_card.md").write_text(render_data_card(meta), encoding="utf-8")
    log(f"done: {out_dir}")
    return meta
