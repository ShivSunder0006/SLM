# Phase 9: export and quantization

Rendered from `benchmarks/results/*.json`. Checkpoint `step_8170` (`017d19552f71…`), llama.cpp `b13683` (`d5805a310`). Everything ran on CPU in the `edgelm-dev` Docker container on WSL2 (ADR-024), not natively on Windows: AMD Ryzen 7 7435HS, 16 logical CPUs, 7.7 GiB visible.

## Acceptance criteria

| Criterion | Measured | Threshold | Result |
|---|---|---|---|
| P9-AC1 HF export logits | max \|Δ\| 0.00e+00 | ≤ 1e-04 | pass |
| P9-AC2 GGUF metadata | 0 mismatches | 0 | pass |
| P9-AC3 tokenizer parity | 2000 test stories + 10 stress strings, 0 mismatches (BOS included) | 100% | pass |
| P9-AC4 F16 logits (2048 positions) | top-1 99.95%, mean KL 9.90e-08, max \|Δ\| 0.0064 | ≥ 99%, ≤ 1e-3, ≤ 0.1 | pass |
| P9-AC5 PyTorch vs GGUF-F16 PPL (llama.cpp protocol) | 3.6772 vs 3.6773 (0.00%) | ≤ 0.5% | pass |
| P9-AC6 quantization quality | table below | all measured | pass |
| P9-AC7 CPU benchmark | 12 rows | 3 formats × 2 thread counts × prompt/gen | pass |
| P9-AC8 one llama.cpp commit | absent (checked again in Phase 10) | same commit | pass |
| P9-AC9 game winners vs FP32 (1827 contexts) | Q8_0 99.12%, Q4_K_M 97.10% | ≥ 98% | **fail** |

## Quantization quality (P9-AC6)

| Format | Size (MB) | PPL (test.txt, c 512) | ΔPPL vs F16 | Mean KLD vs F16 | Same top token | distinct-2 | mean rep-4 | tokens until divergence |
|---|---|---|---|---|---|---|---|---|
| F16 | 201.7 | 3.6773 ± 0.0069 | — | — | — | 0.5290 | 0.0270 | — |
| Q8_0 | 107.3 | 3.6801 ± 0.0069 | +0.0028 | 0.000171 | 99.40% | 0.5242 | 0.0236 | 101.8 |
| Q4_K_M | 61.8 | 3.7157 ± 0.0069 | +0.0384 | 0.007969 | 96.09% | 0.5091 | 0.0341 | 24.4 |

Generations: greedy, up to 300 new tokens, 50 Phase 8 prompts. SHA-256: F16 `ace4ce1d3bfc…`, Q8_0 `04ad80725237…`, Q4_K_M `4163bb7e5b71…`.

## Tug of Words winners (P9-AC9, ADR-023)

87 pool triples, 1827 clue contexts; the winner is the sign of the relative score s − s0.

| Format | same winner as FP32 | mean \|Δ log-odds\| | max \|Δ log-odds\| |
|---|---|---|---|
| F16 | 100.00% | 0.0010 | 0.0048 |
| Q8_0 | 99.12% | 0.0322 | 0.1750 |
| Q4_K_M | 97.10% | 0.2049 | 1.1690 |

## Desktop CPU (P9-AC7)

`llama-bench -p 128 -n 128 -t 4,8 -r 5 -o json`, tokens/s (mean ± sd).

| Format | threads | prompt 128 | generate 128 |
|---|---|---|---|
| F16 | 4 | 1577.5 ± 112.5 | 121.8 ± 5.9 |
| F16 | 8 | 2612.5 ± 124.5 | 117.1 ± 4.8 |
| Q8_0 | 4 | 1445.7 ± 131.1 | 218.7 ± 0.6 |
| Q8_0 | 8 | 1730.8 ± 24.8 | 193.4 ± 17.4 |
| Q4_K_M | 4 | 1613.3 ± 97.5 | 310.3 ± 2.9 |
| Q4_K_M | 8 | 2500.1 ± 20.7 | 315.0 ± 9.0 |

These are Docker-on-WSL2 numbers from one desktop; phone numbers come in Phase 10.
