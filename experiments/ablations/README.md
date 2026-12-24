# Phase 6 ablations

Two architecture questions for the 100M model, answered with matched proxy runs, plus a short
learning-rate stability probe on the 100M model itself. The plan is in
`docs/EdgeLM-100M_ROADMAP.md` (Phase 6). The design notes and the pre-registered rules are in
`docs/decisions.md` (ADR-018).

| Run | Config | Params | What it decides |
|---|---|---|---|
| `gqa` | `configs/ablation_proxy_gqa.yaml` | 17,308,800 | baseline: d384 L9 H6 KV2 ffn1024, tied |
| `mha` | `configs/ablation_proxy_mha.yaml` | 17,308,032 | GQA vs MHA (L8 KV6) |
| `untied` | `configs/ablation_proxy_untied.yaml` | 20,454,528 | tied vs untied embeddings |
| `lr3e-4`, `lr6e-4`, `lr1.2e-3` | `configs/ablation_lrprobe_100m.yaml` + `--override train.lr_peak=…` | 100,687,104 | peak LR for the full run |

The proxies train 150M tokens each (1,144 steps of 131,072 tokens) with the same seed, data order
and schedule. The LR probes are 100 steps of the 100M configuration with a 30-step warmup.

## Reproduce

1. On Kaggle (GPU T4 ×2, dataset `edgelm-tinystories-v1` attached), run
   `notebooks/kaggle/02_ablations.ipynb` with **Save & Run All**. It clones the code at the tag
   in cell 3, runs the six runs one after another, and writes `/kaggle/working/abl_metrics.zip`.
2. Unzip it and run the analysis on the metrics:

   ```
   python experiments/ablations/analyze.py --runs-dir <unzipped>/runs \
       --out-json benchmarks/results/ablations.json --out-md docs/ablation_report.md \
       --plots-dir experiments/ablations/plots --run-status <unzipped>/runs.json \
       --data-meta benchmarks/results/phase2_full_meta.json
   ```

`analyze.py` reads only `metrics.jsonl` files, the configs and the val document-length
percentiles. It never reads the test split.

## Decision rules (pre-registered)

- **Attention:** keep GQA (L15, KV4) unless the MHA proxy's final val loss is lower by more
  than 0.02 nats; then switch to MHA L13 (98,324,736 params).
- **Embeddings:** keep tied unless the untied proxy is lower by more than 0.03 nats.
- **Peak LR:** 6e-4 unless that probe is unstable, in which case 3e-4. Use 1e-3 only if the
  1.2e-3 probe is stable and lower than 6e-4 by more than 0.05 nats.
- **Unstable** means any of these, after the warmup steps: train loss more than 0.5 nats above its
  EMA (decay 0.98), loss scale below 1, max grad norm above 10× its median, or a non-finite loss.
- **Final val loss** is the mean of the last 3 val evals.
- A missing or incomplete run keeps the default and is reported as such.
- There is one seed per configuration, so a difference inside a threshold is reported as "no
  detectable difference".

Context length is not ablated. It stays 512 because the val p95 document length (378 tokens,
`benchmarks/results/phase2_full_meta.json`) is at most 512.
