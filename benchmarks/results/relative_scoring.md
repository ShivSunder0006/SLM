# Relative scoring on the game pool (ADR-023 change 2, post hoc)

Pool: `game_pool.jsonl` (`0de6d9eb9970…`, 87 triples). Recomputed from the stored Phase 8b scores; no model was run. Relative score = s − s0. **Post hoc:** the pool and this rule were chosen after Phase 8b was scored, and Phase 8b failed as pre-registered (ADR-022 result).

| Scorer | triples | win (rel) | win (raw) | far win (rel) | far win (raw) | last clue wins (rel) | neutral tilt > 2:1 | mean swing | neutral swing |
|---|---|---|---|---|---|---|---|---|---|
| transformer (step 8170) | 87 | 90.0% | 88.3% | 86.8% | 84.1% | 49.6% | 47.9% | 3.230 | 0.876 |
| 5-gram (pre-registered) | 87 | 25.3% | 50.0% | 25.3% | 50.0% | 25.3% | 29.9% | 0.524 | 0.524 |
| transformer, same triples as clue-aware | 57 | 88.9% | 86.3% | 84.2% | 81.9% | 49.7% | 48.5% | 3.194 | 0.924 |
| clue-aware (supplementary) | 57 | 85.7% | 78.4% | 78.7% | 74.9% | 50.6% | 53.2% | 3.308 | 1.100 |

The clue-aware baseline exists only in run 2, so its row covers the run-2 part of the pool; the row above it is the transformer on the same triples. The 5-gram never sees a clue: its 4-token context reaches back only past the frame's start, so any prefix shifts it by the same amount whatever the clue says. A tie (no shift) counts as a loss.

Neutral tilt: share of neutral clues that move the relative score by more than ln 2 (odds beyond 2:1).
