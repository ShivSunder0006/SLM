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
| A | [TO MEASURE] | [TO MEASURE] | 0 | [TO MEASURE] | [TO MEASURE] | [TO MEASURE] | [TO MEASURE] |
| B | [TO MEASURE] | [TO MEASURE] | [TO MEASURE] | [TO MEASURE] | [TO MEASURE] | [TO MEASURE] | [TO MEASURE] |

Quota meter readings (h:mm of 30 h):

| Session | Before | After |
|---|---|---|
| A | [TO MEASURE] | [TO MEASURE] |
| B | [TO MEASURE] | [TO MEASURE] |

## Review between sessions

The go/no-go for each next session, from `metrics.jsonl`, the guard report and W&B. It covers
resume discontinuities, loss-scale collapse, grad-norm drift, throughput regressions and val
loss at the epoch boundaries.

[TO MEASURE]

## Incidents and deviations

None yet. A deviation (for example an LR rollback after an unrecovered spike, or an early stop
at an epoch boundary) is logged here with the step, the reason and the command used.
