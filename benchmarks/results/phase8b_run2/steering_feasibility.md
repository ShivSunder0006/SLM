# Phase 8b: Tug of Words feasibility (ADR-022)

Rendered from `/kaggle/working/results/steering_feasibility.json`. Checkpoint step 8170 (`017d19552f71…`), frames `frames_v2.jsonl` (`9067ac61cbff…`, 150 triples, AI-drafted before any scoring). The n-gram baseline is fitted on the train split only (order 5, discount 0.75).

| Criterion | Threshold | Transformer | n-gram (same triples) | Result |
|---|---|---|---|---|
| P8b-AC1 balanced triples | ≥ 60 | 57 | 72 (own) | **fail** |
| P8b-AC2 clue moves score | ≥ 80.0% | 88.9% | 24.6% | pass |
| P8b-AC2 clue makes target win | ≥ 50.0% | 86.3% | 50.0% | (with the row above) |
| P8b-AC3 last clue wins | ≤ 80.0% | 48.8% | 50.0% | pass |
| P8b-AC4 win rate with fillers | advantage ≥ 15.0% | 81.9% | 50.0% | pass (advantage 31.9%) |

Mean swing per clue (nats): transformer 3.194, n-gram 0.538; neutral clues: transformer 0.924.

The pre-registered n-gram sees only the last 4 tokens, which lie inside the frame, so it cannot see any clue. The supplementary baseline below adds story-level co-occurrence (train split) and can; it is **not** an acceptance criterion.

| Supplementary (same triples) | move | win | win with fillers | last clue wins |
|---|---|---|---|---|
| clue-aware n-gram + co-occurrence | 85.7% | 78.4% | 74.9% | 50.3% |

## Most and least balanced triples (no clue)

| Triple | a | b | score (nats) |
|---|---|---|---|
| r2_019 | ball | toy | -0.025 |
| r2_040 | store | park | +0.036 |
| r2_047 | tree | rock | -0.038 |
| r2_036 | stick | key | +0.053 |
| r2_106 | spider | bug | -0.058 |
| r2_044 | string | wagon | -0.067 |
| r2_143 | cake | soup | -0.095 |
| r2_027 | sofa | tree | -0.105 |
| r2_074 | bug | worm | +0.107 |
| r2_101 | sand | dirt | -0.117 |
| r2_089 | room | shoes | +8.915 |
| r2_007 | pocket | yard | +8.437 |
| r2_121 | curtains | tree | -7.984 |
| r2_006 | toys | hat | +7.129 |
| r2_056 | window | house | +6.766 |
| r2_105 | bed | basket | +6.319 |
| r2_062 | bus | boat | +5.851 |
| r2_135 | tree | fence | +5.750 |
| r2_118 | rock | plant | +5.702 |
| r2_069 | rug | bed | -5.616 |
