# EdgeLM-100M training log (Phase 7)

The full pretraining run of `configs/edgelm_100m.yaml` on Kaggle 2× T4. It records the frozen
config, each Kaggle session, and every incident and deviation. `scripts/summarize_pretrain.py`
reads the session table below (GPU-h and incidents) into `benchmarks/results/pretrain_summary.json`.
Everything else comes from `metrics.jsonl`.

## Frozen run

| Item | Value |
|---|---|
| Code tag | `pretrain-v1` |
| Config | `configs/edgelm_100m.yaml` |
| Config hash | `59f8679b4868828a80663b886b0213f67fdec6676025f7b3552a076207f9cedf` |
| Model | d768 L15 H12 KV4 ffn2048, tied, 100,687,104 params (ADR-019) |
| Batch | micro_bs 16 × grad_accum 16 × 2 GPUs × 512 = 262,144 tokens per step, compile on (ADR-017) |
| LR | peak 6.0e-4, min 6.0e-5, warmup 200, cosine (ADR-019) |
| Token budget | 8,170 steps = 2,141,716,480 tokens = 3.9999 epochs of 535,447,840 train tokens (ADR-020) |
| Checkpoints | every 200 steps and at each session's end, to the private Hub repo `<hf-user>/edgelm-100m-ckpt` |
| Session cap | `max_session_hours` 8.6 (counted from trainer start) |

The planned session split, at the Phase 5 sweep rate of 45,280 tok/s `[ESTIMATE]`: Session A covers
steps 0 → 5,347 in 8.6 h, and Session B covers 5,347 → 8,170 in about 4.5 h. The real stop step
of Session A depends on the measured throughput.

## Sessions

GPU-h is the Kaggle quota meter after the session minus before it (h:mm). Times are UTC.

| Session | Start UTC | End UTC | Start step | End step | Tokens | GPU-h | Incidents |
|---|---|---|---|---|---|---|---|
| A | 2026-12-25 04:06:57 | 2026-12-25 12:45:03 | 0 | 4,862 | 1,274,544,128 | 8:38 | none |
| B | 2026-12-25 12:56:51 | 2026-12-25 18:34:38 | 4,862 | 8,170 | 867,172,352 | 5:38 | val rise of 0.0016 across epoch boundary 3 (guard warning; early-stop rule applied, see below) |

GPU-h for both sessions is Kaggle's reported runtime (A: 8 h 38 m 22 s, B: 5 h 38 m 6 s, T4 ×2),
not a quota-meter
difference: the meter was not read before A or after B. The meter can bill slightly more than the runtime
(Phase 5: 1.37 quota-h for a 1.32 h session).

Quota meter readings (h:mm of 30 h):

| Session | Before | After |
|---|---|---|
| A | not recorded | 11:58 |
| B | 11:58 | not recorded |

## Review between sessions

The go/no-go for each next session, from `metrics.jsonl`, the guard report and W&B. It covers
resume discontinuities, loss-scale collapse, grad-norm drift, throughput regressions and val
loss at the epoch boundaries.

**After Session A (2026-12-25): go for Session B.** Sources: `pretrain_A.zip` (`guard_A.json`,
`pretrain_summary_partial.json`, `verify_A.json`, `metrics.jsonl`).

- Stopped at the 8.6 h cap (`max_session_hours`) at step 4,862 of 8,170 (2.380 epochs), exit code 0;
  the guard did not kill and logged no warnings. Step-0 loss 9.1785 vs ln(8192) = 9.0109 (pass, tol 0.3).
- Final checkpoint `step_4862` verified on the Hub: config hash `59f8679b…`, commit `5645fa1`, ok.
- Val loss (fixed eval batches): 1.1618 at step 2,000 (end of epoch 1), 1.0682 at step 4,000 (end of
  epoch 2), 1.0487 at step 4,862 (best). No rise across either epoch boundary (1.1538 at 2,100;
  1.0667 at 4,100).
- No spikes, no skipped steps after warmup (0 of 4,662), no non-finite losses; minimum loss scale
  65,536.
- Grad-norm median by window: 0.242 (steps 201–999), 0.159, 0.137, 0.129, 0.128 (4,000–4,861); max
  after step 1,000 is 0.315. No drift.
- Throughput: session median 41,684 tok/s, 7.9% below the Phase 5 sweep reference of 45,280 (within
  the 10% warning threshold), flat across the session (41,537–41,643 by 1,000-step window). Peak
  memory 6.08 GB. So Session A stopped at step 4,862, not the 5,347 planned at the sweep rate.
- Session B needs 3,308 steps: about 5.8 h of training at 41.5k tok/s `[ESTIMATE]`, inside the
  8.6 h cap.

**After Session B (2026-12-26): run complete.** Sources: `pretrain_B.zip` (`guard_B.json`,
`pretrain_summary.json`, `val_full.json`, `verify_B.json`, `metrics.jsonl`).

- Resumed from `step_4862`: all six continuity checks pass (first step 4,863, LR 2.588e-4 matches the
  schedule, data state {epoch 2, cursor 397,760} as expected, W&B run `m1mulv4s` unchanged, first loss
  0.9956 is 0.0062 from the pre-stop EMA 1.0018, tol 0.05).
- Reached step 8,170 = 2,141,716,480 tokens (3.9999 epochs), stop reason `done`, exit code 0; the
  guard did not kill. Final checkpoint `step_8170` verified on the Hub (hash `59f8679b…`, commit `5645fa1`).
- Throughput: session median 43,809 tok/s (A: 41,489). Whole run: 42,377 tok/s mean.
- No spikes, 0 skipped steps after warmup (of 7,970), no non-finite losses, minimum loss scale 65,536.
- Val loss (fixed eval batches): end of epoch 3 1.0204 (step 6,100); final 1.0057 at step 8,170 (best).
  Full val (all 5,308 chunks of 512, packed, fp16): 0.9946, ppl 2.704 (`val_full.json`).
- 10 samples generated from `step_8170` (`pretrain_samples.json`).

## Incidents and deviations

- **Epoch boundary 3, val rise (Session B).** Val loss on the fixed eval batches went from 1.0204
  (step 6,100, end of epoch 3) to 1.0221 (step 6,200), +0.0016. The guard warned (warn-only rule).
  The roadmap rule is "finish that epoch and use the best-val checkpoint"; the epoch after boundary 3
  is epoch 4, the last of the run, so training continued to step 8,170 with no change to the plan.
  Val then kept falling: the best-val checkpoint is the final one, `step_8170` (1.0057). The summary
  records this as `early_stop_rule_triggered: true`. No other deviations: no overrides, no rollback,
  config hash unchanged across both sessions.

A deviation (for example an LR rollback after an unrecovered spike, or an early stop
at an epoch boundary) is logged here with the step, the reason and the command used.
