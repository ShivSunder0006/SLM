# Scaling comparison (Phase 8)

**different token budgets: confounded.** The models were trained for different numbers of tokens, so the differences mix model size with training budget.

Protocol: doc (per story, sliding window 512/256), test split. Rendered from `benchmarks/results/scaling.json`.

| Model | Params | Shape (d, L, H, KV, ffn) | Tokens seen | Test PPL | Test BPB | Source |
|---|---|---|---|---|---|---|
| pilot | 12,587,904 | 384, 6, 6, 2, 1024 | 199,950,336 | 3.7544 | 0.4679 | evaluated |
| 100m | 100,687,104 | 768, 15, 12, 4, 2048 | 2,141,716,480 | 2.5505 | 0.3311 | test_access_log (/kaggle/working/results/eval_100m.json) |

![scaling](scaling.png)

Notes:

- The Phase 6 17.3M GQA proxy is not included: its checkpoint was deleted after the ablation run to free disk (only metrics.jsonl was kept), and Phase 8 does not retrain.
