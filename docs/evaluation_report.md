# EdgeLM-100M evaluation report (Phase 8)

Rendered by `scripts/render_eval_reports.py` from `benchmarks/results/eval_100m.json`; every number below comes from that file or the files it names.

## Setup

| Item | Value |
|---|---|
| Checkpoint | step 8,170, 2,141,716,480 tokens, 100,687,104 params |
| Checkpoint sha256 | `017d19552f71a3bd5877019f2f02203f3626475b0638802e896d274625a14162` |
| Config hash | `59f8679b4868828a80663b886b0213f67fdec6676025f7b3552a076207f9cedf` |
| Evaluated | 2026-12-26T06:02:23Z on Tesla T4, torch 2.11.0+cu130, commit `1411ce40278e` |
| Data meta sha256 | `76fcabcd90e7c911c15eeb069bd3df117ec25fbda478ff461e961c22d6dad2ae` |
| Tokenizer sha256 | `71c981addd874e3972c05e6f985b8c65bca061e5fd18387d00174ac9d747c12a` |
| Scoring | FP32, context 512, sliding-window stride 256 |

## Perplexity and bits per byte

Doc protocol: each story `[BOS] story [EOS]` scored on its own; BOS is never a target, EOS always is; BPB divides the total NLL (in bits) by the UTF-8 bytes of the story text. The llama.cpp protocol mirrors `llama-perplexity` at the pinned tag (test.txt, chunks of 512, second half of each chunk scored), so its PPL is not comparable with the doc protocol's.

| Split | Protocol | PPL | BPB | NLL/token | Targets | Bytes |
|---|---|---|---|---|---|---|
| val | doc | 2.5500 | 0.3310 | 0.9361 | 2,704,089 | 11,032,498 |
| test | doc | 2.5505 | 0.3311 | 0.9363 | 2,658,453 | 10,844,211 |
| test | llamacpp | 3.6772 | n/a | 1.3022 | 1,330,590 | n/a |

Test-set access: 1 logged evaluation(s) of this checkpoint in `benchmarks/results/test_access_log.json` (2026-12-26T06:05:56Z completed).
Every earlier decision (Phases 5-7) used the val split.

### Baseline (optional)

**baseline may have seen these stories in training: not a clean comparison.**

| Model | Params | Test BPB | Texts | Bytes |
|---|---|---|---|---|
| `roneneldan/TinyStories-33M` (own tokenizer) | 68,514,048 | 0.4750 | 13,537 | 10,844,211 |
| EdgeLM-100M (doc protocol) | 100,687,104 | 0.3311 | 13,537 | 10,844,211 |

## Generations

50 prompts (25 handwritten, 25 first sentences of val stories; none occurs in a test story). Greedy, plus sampling at temperature 0.8, top-k 40, top-p 0.95 with seeds 0, 1, 2; at most 300 new tokens, stopping at EOS. Texts: `benchmarks/results/generations_100m.json`.

| Set | Texts | distinct-1 | distinct-2 | distinct-3 | rep-4 (mean) | EOS rate | Mean tokens |
|---|---|---|---|---|---|---|---|
| greedy | 50 | 0.1232 | 0.5325 | 0.8085 | 0.0258 | 0.920 | 165.3 |
| sampled_seed0 | 50 | 0.1270 | 0.5753 | 0.8543 | 0.0152 | 0.920 | 186.6 |
| sampled_seed1 | 50 | 0.1297 | 0.5710 | 0.8576 | 0.0168 | 0.900 | 180.0 |
| sampled_seed2 | 50 | 0.1294 | 0.5794 | 0.8640 | 0.0117 | 0.900 | 179.8 |
| sampled_all | 150 | 0.0668 | 0.4296 | 0.7546 | 0.0146 | 0.907 | 182.1 |
| val reference (real stories) | 150 | 0.0722 | 0.4579 | 0.7815 | 0.0076 | 1.000 | 193.9 |

Corpus-level distinct-n falls as a set grows, so compare sets of the same size: `sampled_all` (150 texts) with the val reference (150 whole stories); the generations are continuations after a one-sentence prompt.

## Efficiency (one GPU)

| Metric | Value |
|---|---|
| Prefill, batch 1, context 512, fp16 | 19,992 tok/s (25.61 ms per pass) |
| Naive decode (no KV cache), fp16, prompt 128 | 41.5 tok/s, **not representative** of deployment decode |
| Peak memory (allocated / reserved) | 0.68 / 14.47 GB |
| Training (Phase 7, 2x T4) | 42,377 tok/s mean, 2,141,716,480 tokens, 14.27 GPU-h |

## Reading these numbers

- **Doc protocol vs the Phase 7 full-val loss.** Phase 7's full-val number came from `scripts/eval_val_loss.py`, which scores packed 512-token chunks cut without regard to story boundaries, so many targets have little or cross-story context. The doc protocol scores every story from its own BOS in FP32. The two are different protocols and their numbers are not comparable.
- **llama.cpp protocol vs doc protocol.** `test.txt` joins the stories with blank lines and no BOS/EOS between them, a layout the model never saw in training, and chunks cut across story boundaries. Its higher PPL is expected; it exists to match the GGUF model in Phase 9 with the same tool, not to be compared with the doc protocol.
- **Baseline.** Besides possibly having seen these stories, the baseline was trained on the original TinyStories release, a different mix from the GPT-4-only V2 used here, so the comparison is not clean in either direction.
- **Peak memory.** The efficiency section runs after the batched perplexity scoring; resetting the peak statistics does not release memory the caching allocator already holds, so *reserved* reflects that earlier scoring. *Allocated* is the measure of what the prefill and decode benchmarks needed.

## Scaling

See `experiments/scaling/scaling_report.md` (**different token budgets: confounded**).

## Determinism (P8-AC1)

A second run reproduced the shared sections (val, generations, prompts, checkpoint, settings) exactly, ignoring seconds, timestamp_utc, checkpoint.path, prompts.prompts_in_test, settings.protocols, settings.split. Report: `benchmarks/results/eval_determinism.json`.

Error analysis: [error_analysis.md](error_analysis.md).
