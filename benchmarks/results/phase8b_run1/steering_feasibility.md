# Phase 8b: Tug of Words feasibility (ADR-022)

Rendered from `/kaggle/working/results/steering_feasibility.json`. Checkpoint step 8170 (`017d19552f71…`), frames `frames.jsonl` (`250c7bcae59d…`, 101 triples, AI-drafted before any scoring). The n-gram baseline is fitted on the train split only (order 5, discount 0.75).

| Criterion | Threshold | Transformer | n-gram (same triples) | Result |
|---|---|---|---|---|
| P8b-AC1 balanced triples | ≥ 60 | 30 | 37 (own) | **fail** |
| P8b-AC2 clue moves score | ≥ 80.0% | 92.2% | 26.7% | pass |
| P8b-AC2 clue makes target win | ≥ 50.0% | 92.2% | 50.0% | (with the row above) |
| P8b-AC3 last clue wins | ≤ 80.0% | 51.7% | 50.0% | pass |
| P8b-AC4 win rate with fillers | advantage ≥ 15.0% | 88.3% | 50.0% | pass (advantage 38.3%) |

Mean swing per clue (nats): transformer 3.299, n-gram 0.499; neutral clues: transformer 0.787.

## Most and least balanced triples (no clue)

| Triple | a | b | score (nats) |
|---|---|---|---|
| t100 | grass | hay | +0.003 |
| t053 | river | mud | -0.006 |
| t013 | cat | fish | -0.010 |
| t034 | apple | flower | +0.125 |
| t068 | bell | doorbell | -0.169 |
| t054 | cookie | banana | -0.202 |
| t029 | cart | swing | -0.213 |
| t049 | basket | bucket | -0.262 |
| t031 | bottle | ball | -0.267 |
| t052 | wagon | rope | +0.279 |
| t005 | window | tent | +10.925 |
| t078 | ocean | book | +9.301 |
| t070 | crib | car | +9.293 |
| t089 | button | doorbell | +8.356 |
| t030 | picture | fence | +7.644 |
| t085 | sky | attic | +7.319 |
| t096 | tree | barn | +6.808 |
| t080 | grass | zoo | +6.594 |
| t014 | bike | horse | +5.965 |
| t062 | tree | wall | +5.900 |
