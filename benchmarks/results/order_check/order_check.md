# Word-order check (ADR-023 change 3)

Checkpoint step 8170 (`017d19552f71…`), pairs `order_pairs.jsonl` (`e8dcc68f7ad0…`, 40 items). Relative scores, FP32. Pre-registered, one run.

| Criterion | Threshold | Transformer | 5-gram | Clue-aware | Result |
|---|---|---|---|---|---|
| P8c-AC1 contexts right | ≥ 70.0% | 65.0% | 26.2% | 50.0% | **fail** |
| P8c-AC2 items with both right | ≥ 50.0% | 32.5% | 0.0% | 0.0% | **fail** |

Largest score difference between an item's two clues: 5-gram 0.00e+00, clue-aware 0.00e+00 nats (both see the same tokens; a tie counts as a loss for one of the two contexts).

| Template | items | contexts right | both right |
|---|---|---|---|
| A | 11 | 63.6% | 36.4% |
| B | 17 | 52.9% | 5.9% |
| C | 6 | 75.0% | 50.0% |
| D | 6 | 91.7% | 83.3% |
