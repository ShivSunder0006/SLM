# Data card: EdgeLM TinyStories shards (`edgelm-tinystories-v1`)

Rendered by `edgelm.data.stats.render_data_card` from `meta.json`. Don't edit the
measured values by hand; re-run `scripts/prepare_data.py --data-card docs/data_card.md`.

## Source

| Field | Value |
|---|---|
| Dataset | `roneneldan/TinyStories` (HF Hub) |
| License | CDLA-Sharing-1.0 (HF dataset card) |
| Revision | `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64` |
| `TinyStoriesV2-GPT4-train.txt` SHA-256 | `6418d412de72888f52b5142c761ac21a582f7d1166f0bfbdb5f03ccfdec90443` |
| `TinyStoriesV2-GPT4-valid.txt` SHA-256 | `6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d` |

Both files are pooled before splitting, because the official valid split overlaps train.

## Pipeline

1. Parse on `<|endoftext|>` delimiters.
2. Normalize: fix mojibake, NFC, curly quotes/dashes/ellipses to ASCII, collapse spaces,
   keep single `\n` paragraph breaks, strip.
3. Filter: drop stories under `min_chars` characters and over the `max_chars_quantile`
   character length; drop stories with characters outside printable ASCII + `\n`.
4. Exact dedup on SHA-1 of the lowercased, whitespace-collapsed story (first kept).
5. Split by `int(key[:8], 16) % 10000`: < 50 test, < 100 val, else train.
6. Contamination: drop val/test stories whose word 13-gram coverage by train is >= 0.8.
7. Tokenizer: byte-level BPE trained on a 25% key-bucket sample of **train only**.
8. Shards: train shuffled with `np.random.default_rng(shuffle_seed)`;
   val/test in key order.

## Stories per stage

| Stage | Stories |
|---|---|
| Raw stories parsed | 2,745,125 |
| Dropped: shorter than min_chars (50) | 15 |
| Dropped: longer than max_chars | 2,743 |
| Dropped: disallowed characters | 227 |
| Dropped: exact duplicates | 0 |
| Dropped: contaminated eval stories | 0 |
| Final stories | 2,742,140 |

max_chars (the `max_chars_quantile` character length): 3,319

## Splits

| Split | Documents | Tokens | p50 | p90 | p95 | p99 |
|---|---|---|---|---|---|---|
| train | 2,714,881 | 535,447,840 | 176 | 266 | 369 | 559 |
| val | 13,722 | 2,717,811 | 177 | 271 | 378 | 568 |
| test | 13,537 | 2,671,990 | 177 | 264 | 365 | 569 |

Token lengths are per document, BOS and EOS included.

## Token statistics

| Statistic | Value |
|---|---|
| Vocabulary size | 8,192 |
| Characters per token (train, BOS/EOS excluded) | 4.1019 |
| Unigram entropy of train tokens (nats) | 5.8305 |
| Tokenizer training stories (train only) | 677,376 |
| `tokenizer.json` SHA-256 | `71c981addd874e3972c05e6f985b8c65bca061e5fd18387d00174ac9d747c12a` |
| Round-trip check (val stories, mismatches) | 10,000 checked, 0 mismatches |

## Contamination (word 13-grams, train -> eval)

Partial overlap is descriptive, not a defect: TinyStories is formulaic. Stories at or
above the threshold are dropped from val/test, never moved to train.

| Split | Eval stories | Flagged (dropped) | Mean coverage |
|---|---|---|---|
| val | 13,722 | 0 | 0.0742 |
| test | 13,537 | 0 | 0.0735 |

Coverage histogram (val + test, before dropping):

| Coverage | Stories |
|---|---|
| [0.0, 0.1) | 19,151 |
| [0.1, 0.2) | 6,447 |
| [0.2, 0.3) | 1,417 |
| [0.3, 0.4) | 198 |
| [0.4, 0.5) | 40 |
| [0.5, 0.6) | 5 |
| [0.6, 0.7) | 1 |
| [0.7, 0.8) | 0 |
| [0.8, 0.9) | 0 |
| [0.9, 1.0] | 0 |

## Output files

| File | Contents |
|---|---|
| `{split}.bin` | uint16 little-endian token ids, documents back to back |
| `{split}_doc_offsets.npy` | int64 start offset of each document |
| `meta.json` | counts, SHA-256s, source revision, seeds, thresholds, stats |
| `contamination_report.json` | coverage reports per eval split |
| `test.txt` | test stories joined by a blank line (for `llama-perplexity`) |
| `tokenizer/` | `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json` |

Each document is `[BOS] story [EOS]` with `<|bos|>`=0, `<|eos|>`=1 (`<|pad|>`=2 unused).

## `meta.json` schema

| Key | Meaning |
|---|---|
| `format_version` | Schema version (1) |
| `source` | `hf_repo`, `revision`, `files_sha256` of the raw files |
| `config` | The data-prep config used |
| `sample_frac` | Dev subsample fraction, or null for the full run |
| `vocab_size`, `dtype` | 8192, `uint16` |
| `special_tokens` | Token strings and ids |
| `tokenizer` | `source` (train split only), sample rule, `n_training_stories`, SHA-256s |
| `seeds` | `shuffle_seed` |
| `filter_counts`, `max_chars`, `charset_drop_top_chars` | Filter stage counts |
| `splits` | Per split: files, `n_docs`, `n_tokens`, `n_chars`, SHA-256s, `order` |
| `contamination` | Reports for `val`, `test`, `all` |
| `roundtrip_check` | decode(encode(s)) == s on up to 10,000 val stories |
| `stats` | Length percentiles, chars per token, train unigram entropy |
| `test_txt` | `file`, `n_docs`, `sha256` |
