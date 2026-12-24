# EdgeLM ablation report

Rendered by `experiments/ablations/analyze.py` from `benchmarks/results/ablations.json`; every number below is read from that file. All decisions use the val split; no test data is read.

## Decisions

| Question | Choice | Evidence |
|---|---|---|
| Attention | **GQA** | MHA advantage -0.0049 nats vs threshold 0.0200: no detectable difference |
| Embeddings | **tied** | untied advantage -0.0088 nats vs threshold 0.0300: no detectable difference |
| Peak LR | **0.0006** | lr 6e-4 stable |
| Context length | **512** (kept) | val p95 document length 378 tokens vs threshold 512; not ablated |

No change to `configs/edgelm_100m.yaml`: the full model keeps 15 layers, 4 KV heads, tied embeddings and peak LR 0.0006.

## Proxy runs

| Run | Params | Embedding share | FLOPs/token | Status | Tokens | Final val | Wall-clock | Mean tok/s | Max spike | Grad norm max / p50 | Min loss scale | Peak mem |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gqa | 17,308,800 | 18.2% | 125,086,464 | complete | 149,946,368 | 1.4449 | 0.39 h | 112,342 | 0.0382 | 1.0425 / 0.3398 | 32,768 | 10.56 GB |
| mha | 17,308,032 | 18.2% | 122,722,560 | complete | 149,946,368 | 1.4498 | 0.38 h | 115,873 | 0.0390 | 1.1690 / 0.3236 | 65,536 | 9.86 GB |
| untied | 20,454,528 | 15.4% | 125,086,464 | complete | 149,946,368 | 1.4537 | 0.39 h | 111,499 | 0.0378 | 1.0644 / 0.3177 | 65,536 | 10.62 GB |

Matching: GQA and MHA parameters differ by 0.004% and FLOPs per token by 1.9%. Same seed: yes; same token budget: yes; same tokens trained: yes; same tokens per step: yes. Final val is the mean of the last 3 val evals.

## LR probes (full model)

| Run | Peak LR (config / logged) | Status | Final val | Max spike (step) | Grad norm max / p50 | Min loss scale | Unstable |
|---|---|---|---|---|---|---|---|
| lr3e-4 | 0.0003 / 0.0003 | complete | 3.3255 | -0.0715 (32) | 1.2757 / 0.5943 | 65,536 | no |
| lr6e-4 | 0.0006 / 0.0006 | complete | 3.2127 | -0.0679 (32) | 1.8025 / 0.4270 | 65,536 | no |
| lr1.2e-3 | 0.0012 / 0.0012 | complete | 3.8310 | 0.0187 (35) | 5.1206 / 0.5619 | 65,536 | no |

Instability means any of: train loss more than 0.5000 nats above its EMA (decay 0.98), loss scale below 1, or max grad norm above 10.0× its median, all measured after the warmup steps (first step counted: 31). The probes' cosine schedules are short, so they test early-training stability, not final quality.

## Plots

![proxies_val_loss.png](../experiments/ablations/plots/proxies_val_loss.png)

![lr_probes_loss.png](../experiments/ablations/plots/lr_probes_loss.png)

## Limitations

- One seed per configuration: differences inside the thresholds are reported as no detectable difference.
- Proxy scale: the embedding is 18.2% of the GQA proxy's parameters but 6.2% of the full model's, so the proxies exaggerate the tied/untied effect.
- The proxies train 150.0M tokens; the ranking at the full model's budget may differ.

