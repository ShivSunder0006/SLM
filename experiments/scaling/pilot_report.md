# EdgeLM-100M Phase 5 pilot report

**Status: template.** Every `[TO MEASURE]` field is filled from the Kaggle run's
`results.zip` (`pilot_summary.json`, `throughput_t4x2.json`, `pilot_samples.json`, metrics and
logs) and the Kaggle quota meter. Nothing here is a measurement until it cites one of those files.

- Notebook: `notebooks/kaggle/01_pilot.ipynb`, code commit `[TO MEASURE]` (`code_commit.txt`)
- Session: `[TO MEASURE]` (date, Kaggle environment from cell 1)
- Hardware: Kaggle 2× T4, torch `[TO MEASURE]`, CUDA `[TO MEASURE]`

## P5-AC1: GPU overfit one batch and `@gpu` tests

| Check | Target | Result | Source |
|---|---|---|---|
| `pytest -m gpu` | all pass | `[TO MEASURE]` | `logs/pytest_gpu.log` |
| First step with loss < 0.1 (FP16 + GradScaler) | ≤ 300 | `[TO MEASURE]` | `pilot_summary.json` → `P5-AC1_overfit_gpu` |
| Skipped steps after step 50 | ≤ 1% | `[TO MEASURE]` | same |
| Final loss scale | stable | `[TO MEASURE]` | same |

## P5-AC2: pilot run (12.6M, 200M tokens, 3,051 steps)

| Check | Target | Result | Source |
|---|---|---|---|
| Step-0 loss | 9.01 ± 0.3 (ln 8192 = 9.011) | `[TO MEASURE]` | `P5-AC2_pilot.step0_loss` |
| Final val loss | < 5.8305 nats (train unigram entropy, Phase 2) | `[TO MEASURE]` | `P5-AC2_pilot.final_val_loss` |
| Largest loss excess over its EMA (α = 0.1) | ≤ 0.5 nats | `[TO MEASURE]` at step `[TO MEASURE]` | `P5-AC2_pilot.max_spike_over_ema` |
| Skipped steps after step 50 | rare | `[TO MEASURE]` | `P5-AC2_pilot.skip_rate_after_50` |
| Pilot throughput | — | `[TO MEASURE]` tok/s | `pilot_metrics.jsonl` (`tok_per_s`) |
| Samples read as English (human check) | most of 10 | `[TO MEASURE]` | `pilot_samples.json` |

Samples (5 prompts × greedy / T = 0.8 top-k 40, seeds 0–4): `[TO MEASURE]`, pasted from
`pilot_samples.json`.

## P5-AC3: kill and resume

Killed with SIGKILL of torchrun and all workers at step `[TO MEASURE]` (`kill_report.json`).

| Check | Target | Result |
|---|---|---|
| Resumed from | newest complete checkpoint (`step_1000` expected) | `[TO MEASURE]` |
| First post-resume loss vs pre-kill EMA | within ± 0.05 | `[TO MEASURE]` (Δ = `[TO MEASURE]`) |
| LR at the first post-resume step | = `lr_at(step)` | `[TO MEASURE]` |
| W&B run id | unchanged | `[TO MEASURE]` |
| Data cursor `{epoch, cursor}` | = checkpoint's | `[TO MEASURE]` |
| Replayed steps: max \|Δloss\| before vs after the kill | small (GPU kernels are not bitwise deterministic) | `[TO MEASURE]` |

## P5-AC4: 100M throughput sweep (262,144 tokens per step)

From `benchmarks/results/throughput_t4x2.json`: 5 warmup + 10 timed steps per point,
`torch.cuda.synchronize` around each step, the slowest rank's mean step time. MFU is against
65 TFLOPS FP16 per T4.

| world | compile | micro_bs | grad_accum | status | tok/s | step s (p50) | reserved GB | MFU | SDPA |
|---|---|---|---|---|---|---|---|---|---|
| 1 | off | 8 | 64 | `[TO MEASURE]` | | | | | |
| 1 | off | 16 | 32 | `[TO MEASURE]` | | | | | |
| 1 | off | 32 | 16 | `[TO MEASURE]` | | | | | |
| 1 | off | 64 | 8 | `[TO MEASURE]` | | | | | |
| 1 | on | 8 | 64 | `[TO MEASURE]` | | | | | |
| 1 | on | 16 | 32 | `[TO MEASURE]` | | | | | |
| 1 | on | 32 | 16 | `[TO MEASURE]` | | | | | |
| 1 | on | 64 | 8 | `[TO MEASURE]` | | | | | |
| 2 | off | 8 | 32 | `[TO MEASURE]` | | | | | |
| 2 | off | 16 | 16 | `[TO MEASURE]` | | | | | |
| 2 | off | 32 | 8 | `[TO MEASURE]` | | | | | |
| 2 | off | 64 | 4 | `[TO MEASURE]` | | | | | |
| 2 | on | 8 | 32 | `[TO MEASURE]` | | | | | |
| 2 | on | 16 | 16 | `[TO MEASURE]` | | | | | |
| 2 | on | 32 | 8 | `[TO MEASURE]` | | | | | |
| 2 | on | 64 | 4 | `[TO MEASURE]` | | | | | |

- 1 → 2 GPU scaling at the chosen micro_bs: `[TO MEASURE]`×
- SDPA backend actually used: `[TO MEASURE]` (T4 is sm75, so FlashAttention kernels are
  expected to be unavailable and the memory-efficient kernel is expected `[ESTIMATE]`; the math
  backend would be a red flag)
- **Chosen configuration:** `[TO MEASURE]`. Rule: the fastest `ok` world-2 point with peak
  reserved ≤ 13.5 GB, which leaves ≥ 1.5 GB headroom on a T4. Peak reserved `[TO MEASURE]` GB.

## P5-AC5: 100M smoke test (100 steps on the chosen configuration)

| Check | Target | Result |
|---|---|---|
| Losses finite | all | `[TO MEASURE]` |
| Loss decreasing | mean of last 10 < first 10 | `[TO MEASURE]` → `[TO MEASURE]` |
| Checkpoint save time (1.21 GB, local) | measured | `[TO MEASURE]` s (`ckpt_save_s`) |
| Checkpoint upload time to the Hub | measured | `[TO MEASURE]` s (`upload_seconds`) |
| Upload time vs checkpoint interval | upload ≪ `ckpt_every` × step time | `[TO MEASURE]` |

## P5-AC6: GPU-hours

| Reading | Value |
|---|---|
| Kaggle quota used before the session | `[TO MEASURE]` h |
| Kaggle quota used after the session | `[TO MEASURE]` h |
| This phase | `[TO MEASURE]` h (cap 3.0) |
| Notebook session time since cell 1 | `[TO MEASURE]` h (`session.json`) |

## Decisions for `configs/edgelm_100m.yaml`

| Key | Before | After | Evidence |
|---|---|---|---|
| `train.micro_batch_size` | 32 | `[TO MEASURE]` | chosen sweep point |
| `train.grad_accum_steps` | 8 | `[TO MEASURE]` | 262,144 / (micro_bs × 512 × 2) |
| `train.compile` | false | `[TO MEASURE]` | sweep, compile on vs off |
| `train.total_tokens` | placeholder | set in Phase 7 from `min(4 epochs, 0.85 × tok/s × 16.5 h)` | measured tok/s |

## Risks found for the 18 h run

`[TO MEASURE]`: anything from the review prompt (loss-scale stability, skipped steps, resume
continuity, 1 → 2 GPU scaling, memory headroom, SDPA backend, upload time vs `ckpt_every`).
