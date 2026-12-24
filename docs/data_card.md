# Data card: EdgeLM TinyStories shards (`edgelm-tinystories-v1`)

Rendered by `edgelm.data.stats.render_data_card` from `meta.json`. Don't edit the
measured values by hand; re-run `scripts/prepare_data.py --data-card docs/data_card.md`.

> **Not measured yet.** These values come from the full run in the Kaggle CPU
> notebook (`notebooks/kaggle/00_data_prep_cpu.ipynb`).

## Source

| Field | Value |
|---|---|
| Dataset | `roneneldan/TinyStories` (HF Hub) |
| License | CDLA-Sharing-1.0 (HF dataset card) |
| Revision | `see configs/data_tinystories.yaml` |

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
| Raw stories parsed | [TO MEASURE] |
| After dev subsample | [TO MEASURE] |
| Dropped: shorter than min_chars (50) | [TO MEASURE] |
| Dropped: longer than max_chars | [TO MEASURE] |
| Dropped: disallowed characters | [TO MEASURE] |
| Dropped: exact duplicates | [TO MEASURE] |
| Dropped: contaminated eval stories | [TO MEASURE] |
| Final stories | [TO MEASURE] |

max_chars (the `max_chars_quantile` character length): [TO MEASURE]

## Splits

| Split | Documents | Tokens | p50 | p90 | p95 | p99 |
|---|---|---|---|---|---|---|
| train | [TO MEASURE] | [TO MEASURE] | [TO MEASURE] | [TO MEASURE] | [TO MEASURE] | [TO MEASURE] |
| val | [TO MEASURE] | [TO MEASURE] | [TO MEASURE] | [TO MEASURE] | [TO MEASURE] | [TO MEASURE] |
| test | [TO MEASURE] | [TO MEASURE] | [TO MEASURE] | [TO MEASURE] | [TO MEASURE] | [TO MEASURE] |

Token lengths are per document, BOS and EOS included.

## Token statistics

| Statistic | Value |
|---|---|
| Vocabulary size | [TO MEASURE] |
| Characters per token (train, BOS/EOS excluded) | [TO MEASURE] |
| Unigram entropy of train tokens (nats) | [TO MEASURE] |
| Tokenizer training stories (train only) | [TO MEASURE] |
| `tokenizer.json` SHA-256 | `[TO MEASURE]` |
| Round-trip check (val stories, mismatches) | [TO MEASURE] checked, [TO MEASURE] mismatches |

## Contamination (word 13-grams, train -> eval)

TinyStories is formulaic, so high *partial* overlap is expected and descriptive. Stories
at or above the threshold are dropped from val/test, never moved to train.

| Split | Eval stories | Flagged (dropped) | Mean coverage |
|---|---|---|---|
| val | [TO MEASURE] | [TO MEASURE] | [TO MEASURE] |
| test | [TO MEASURE] | [TO MEASURE] | [TO MEASURE] |

Coverage histogram (val + test, before dropping):

| Coverage | Stories |
|---|---|
| [0.0, 0.1) | [TO MEASURE] |
| [0.1, 0.2) | [TO MEASURE] |
| [0.2, 0.3) | [TO MEASURE] |
| [0.3, 0.4) | [TO MEASURE] |
| [0.4, 0.5) | [TO MEASURE] |
| [0.5, 0.6) | [TO MEASURE] |
| [0.6, 0.7) | [TO MEASURE] |
| [0.7, 0.8) | [TO MEASURE] |
| [0.8, 0.9) | [TO MEASURE] |
| [0.9, 1.0] | [TO MEASURE] |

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
