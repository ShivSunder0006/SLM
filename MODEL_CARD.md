---
license: apache-2.0
language:
  - en
library_name: transformers
pipeline_tag: text-generation
datasets:
  - roneneldan/TinyStories
tags:
  - llama
  - tinystories
  - gguf
  - on-device
---
# EdgeLM-100M

A 100.7M-parameter Llama-compatible language model, trained from scratch on TinyStories. It continues short, simple children's stories, and it is small enough to run offline on a phone. Code, reports and the Android app: [github.com/ShivSunder0006/SLM](https://github.com/ShivSunder0006/SLM).

## Model details

| | |
|---|---|
| Architecture | `LlamaForCausalLM`: RMSNorm, RoPE, SwiGLU, grouped-query attention, no biases |
| Parameters | 100,687,104 (embeddings tied) |
| Layers / width / feed-forward width | 15 / 768 / 2048 |
| Attention heads / key-value heads | 12 / 4 |
| Context length | 512 tokens |
| Tokenizer | Byte-level BPE, 8,192 tokens, trained on the training split only |

## Intended use

- **Good for:** research and teaching on small language models, experiments with on-device inference, and short simple stories.
- **Not for:** chat, instructions, questions, facts, long text, languages other than English, or any decision that matters. It has had no safety tuning. Check its output before showing it to children.

## Training data

- **Source:** TinyStories V2 (GPT-4 generated), [`roneneldan/TinyStories`](https://huggingface.co/datasets/roneneldan/TinyStories), revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`. The dataset card states the licence as CDLA-Sharing-1.0.
- **Cleaning:** 2,745,125 raw stories became 2,742,140. Very short and very long stories were dropped, along with those containing unusual characters.

| Split | Stories | Tokens |
|---|---|---|
| train | 2,714,881 | 535,447,840 |
| val | 13,722 | 2,717,811 |
| test | 13,537 | 2,671,990 |

**Contamination check:** no validation or test story had 80% or more of its 13-word sequences in the training split. Partial overlap is common, because the stories follow similar patterns. On average 7.3% of a test story's sequences also occur in training. See the [data card](https://github.com/ShivSunder0006/SLM/blob/main/docs/data_card.md).

## Training procedure

| | |
|---|---|
| Hardware | 2× NVIDIA T4 (Kaggle, free tier), FP16 with loss scaling |
| Tokens | 2,141,716,480 (4.00 epochs) |
| Optimizer steps | 8,170, 262,144 tokens each |
| Learning rate | peak 0.0006, falling to 6e-05 |
| Time | 14.27 session hours using both GPUs, with 1 planned resume |
| Mean speed | 42,377 tokens/s |
| Final validation loss | 0.9946 on the full validation split |

**Energy:** at most 2.0 kWh for the GPUs in the final training run. This is an upper bound from the 70 W power limit of each of the 2 GPUs, not a measurement. It leaves out the rest of the machine and the earlier experiments.

**Design choices:** small proxy models, one seed each, showed no detectable gain from full multi-head attention or untied embeddings. Results at that scale may not carry over to the full model. See the [ablation report](https://github.com/ShivSunder0006/SLM/blob/main/docs/ablation_report.md).

## Evaluation

Story-by-story perplexity in FP32. Training decisions used the validation split only, and the finished model was evaluated once on the test split. The same test stories were used again later to measure the quantized files.

| | Perplexity | Bits per byte |
|---|---|---|
| Test | 2.5505 | 0.3311 |
| Validation | 2.5500 | 0.3310 |
| Pilot model, 12,587,904 parameters (test) | 3.7544 | 0.4679 |
| TinyStories-33M (test) | not comparable | 0.4750 |

- **Baseline caveat:** TinyStories-33M (68.5M parameters as loaded) may have seen these test stories in training, so this is not a clean comparison.
- **Pilot caveat:** the pilot trained on only 200M tokens, so the gap reflects both size and training length.

Generated text, 50 prompts:

| | Greedy | Sampled | Real validation stories |
|---|---|---|---|
| Ended on its own | 92% | 91% | 100% |
| Repeated 4-token sequences | 2.6% | 1.5% | 0.8% |

Sampled means temperature 0.8, top-k 40 and top-p 0.95, with three seeds per prompt.

## Quantization

| | F16 | Q8_0 | Q4_K_M |
|---|---|---|---|
| Size (MB) | 201.7 | 107.3 | 61.8 |
| Perplexity (llama.cpp method) | 3.6773 | 3.6801 | 3.7157 |
| Change from F16 | reference | +0.0028 | +0.0384 |
| Mean KL divergence from F16 | reference | 0.000171 | 0.007969 |
| Same top token as F16 | reference | 99.40% | 96.09% |
| Tokens before greedy output differs from F16 (mean) | reference | 101.8 | 24.4 |
| Same word-game winner as PyTorch FP32 | 100.00% | 99.12% | 97.10% |

**Q4_K_M failed the word-game check**, which needed at least 98%. Use Q8_0 unless size matters more than accuracy. llama.cpp's method joins stories together, so don't compare these perplexities with the evaluation table.

## On-device performance

Samsung Galaxy S24 FE (s5e9945, Android 17), Q8_0, llama.cpp on the CPU, airplane mode. Medians of 5 runs, in tokens/s.

| Threads | Prompt tokens | Prompt, cooled | Writing, cooled | Prompt, warm | Writing, warm |
|---|---|---|---|---|---|
| 2 | 12 | 1,411 | 239.8 | 1,381 | 232.6 |
| 2 | 128 | 818 | 191.4 | 780 | 185.7 |
| 4 | 12 | 1,838 | 249.9 | 1,678 | 230.3 |
| 4 | 128 | 1,236 | 213.0 | 916 | 142.6 |

The cooled run started at 33.5 °C battery temperature and the warm run at 37.0 °C. With the model loaded, the app used 248 MB of memory (PSS).

## Limitations and risks

- **Synthetic data.** Every training story was written by GPT-4, so the model inherits its style, gaps and biases.
- **Weak coherence.** Characters change, events contradict each other, and some stories repeat or stop early. See the [error analysis](https://github.com/ShivSunder0006/SLM/blob/main/docs/error_analysis.md).
- **Weak on word order and negation.** In a check fixed in advance, it got 65.0% of word-order contexts right, against a pass mark of 70%.
- **Narrow vocabulary.** Prompts outside simple children's stories give poor results.
- **No safety tuning.** The model has no filter against unsuitable output.

## How to use

```python
from transformers import AutoTokenizer, LlamaForCausalLM

repo = "shivsunder0006/edgelm-100m"
tok = AutoTokenizer.from_pretrained(repo)
model = LlamaForCausalLM.from_pretrained(repo)
inputs = tok("Once upon a time, a small turtle", return_tensors="pt")
out = model.generate(**inputs, max_new_tokens=300, do_sample=True, temperature=0.8, top_k=40, top_p=0.95)
print(tok.decode(out[0], skip_special_tokens=True))
```

With llama.cpp (tested at build `b13683`):

```bash
hf download shivsunder0006/edgelm-100m gguf/edgelm-100m-q8_0.gguf --local-dir .
llama-completion -m gguf/edgelm-100m-q8_0.gguf -p "Once upon a time, a small turtle" -n 300 --temp 0.8 --top-k 40 --top-p 0.95
```

For Android, see the [build guide](https://github.com/ShivSunder0006/SLM/blob/main/docs/android.md).

## Files

| File | Bytes | SHA-256 |
|---|---|---|
| `config.json` | 696 | `90f0159599f5d146a516c1a2830fc45f7b11187a81e579523cba44f3eace7523` |
| `generation_config.json` | 87 | `2f3b29eb698d251e0243b2fbb46aca0b79de7eace6b2eb7674b0fb5bf7a6e3bc` |
| `model.safetensors` | 402,763,616 | `55412355b709473bde85e1738b239a71363939d42a813c9582476fc60502a207` |
| `special_tokens_map.json` | 81 | `622416ea7a870fd29173724ded966edde73440e2abe3900be72394080e31e9a7` |
| `tokenizer.json` | 553,594 | `71c981addd874e3972c05e6f985b8c65bca061e5fd18387d00174ac9d747c12a` |
| `tokenizer_config.json` | 248 | `80f6548f232e0117bed8ecc3b43b1f85668ac428fe97172a3a46eb6cb9d365ca` |
| `gguf/edgelm-100m-f16.gguf` | 201,705,312 | `ace4ce1d3bfcec6d037d4e238e35c284b445a4adef7b0fa6cf41b82a3d91b66c` |
| `gguf/edgelm-100m-q8_0.gguf` | 107,335,904 | `04ad807252376873018265d44dde7ad169b8c98a02657e4187888ad8904a6c23` |
| `gguf/edgelm-100m-q4_k_m.gguf` | 61,819,616 | `4163bb7e5b71ba153aa84c54f82a6db72fe2a8b4078b42d0712783263131395f` |
| `eval/eval_100m.json` | 89,680 | `ec539b9220d966fcbbcf2677e87a686f0fb123418869610d9bd71ec5136f5a5b` |
| `eval/generations_100m.json` | 185,049 | `da549ff62c64ef9e00639726fef5b1009fdd0663e5ae6dbef29bc5f9cdd53704` |
| `eval/scaling.json` | 1,761 | `35455879accce521996cbbe792109f43cbb7c7a59ba9e549e1860673dfd263e1` |
| `eval/ablations.json` | 326,384 | `3b0de613707e0811bcef9645919d5caa79c192c00e3cafe2363f681d9b467bb4` |
| `eval/pretrain_summary.json` | 4,737 | `8e708c98c32433e8c7181bb74808a466c1370d03d835d6efdaf74266c2cb90b7` |
| `eval/export_parity.json` | 3,347 | `6dfb6f5701628f625a8f9d4c3a607439e55663d1efc494b3d7c6b088ae4c781c` |
| `eval/quant_files.json` | 593 | `546aaa828b5118cf3b7f1b1e758c187cd41b106eeaf4542f8e4b6dd9f5319427` |
| `eval/quant_quality.json` | 3,627 | `205bf35ed9fafdf44858638250f121bc1e6054f805c9cac3f0f11d20d61e0902` |
| `eval/cpu_bench.json` | 4,944 | `aa6c994f93bcbfe440e13355661f0e2bb9b60f435c510a1c49d9f0ab2cdff5fa` |
| `eval/relative_scoring.json` | 3,117 | `90b6583a49bdeec5960d789930081bef3aa2bfb846137888cdbb2342ae53fbed` |

## Licence and citation

The weights and code are released under Apache-2.0. The training data is CDLA-Sharing-1.0; the evaluation files include text from a few dozen of its stories, which stays under that licence. Inference uses [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT).

```bibtex
@misc{edgelm100m,
  title  = {EdgeLM-100M: a small story model trained from scratch for offline phones},
  author = {ShivSunder0006},
  year   = {2026},
  url    = {https://github.com/ShivSunder0006/SLM}
}
@article{eldan2023tinystories,
  title   = {TinyStories: How Small Can Language Models Be and Still Speak Coherent English?},
  author  = {Eldan, Ronen and Li, Yuanzhi},
  journal = {arXiv preprint arXiv:2305.07759},
  year    = {2023}
}
```

## Number provenance

Rendered by `scripts/render_docs.py`; don't edit this file by hand. Each value comes from the listed key in `benchmarks/results/`, or from the listed fixed source.

<details>
<summary>All rendered values</summary>

| Value | Source |
|---|---|
| 100.7 | `eval_100m.checkpoint.n_params` |
| 100,687,104 | `eval_100m.checkpoint.n_params` |
| 15 | `eval_100m.checkpoint.model.n_layers` |
| 768 | `eval_100m.checkpoint.model.d_model` |
| 2048 | `eval_100m.checkpoint.model.ffn_dim` |
| 12 | `eval_100m.checkpoint.model.n_heads` |
| 4 | `eval_100m.checkpoint.model.n_kv_heads` |
| 512 | `eval_100m.checkpoint.model.max_seq_len` |
| 8,192 | `phase2_full_meta.vocab_size` |
| f54c09fd23315a6f9c86f9dc80f725de7d8f9c64 | `phase2_full_meta.config.revision` |
| 2,745,125 | `phase2_full_meta.filter_counts.raw` |
| 2,742,140 | `phase2_full_meta.filter_counts.final` |
| 2,714,881 | `phase2_full_meta.splits.train.n_docs` |
| 535,447,840 | `phase2_full_meta.splits.train.n_tokens` |
| 13,722 | `phase2_full_meta.splits.val.n_docs` |
| 2,717,811 | `phase2_full_meta.splits.val.n_tokens` |
| 13,537 | `phase2_full_meta.splits.test.n_docs` |
| 2,671,990 | `phase2_full_meta.splits.test.n_tokens` |
| 80% | `phase2_full_meta.config.contamination_threshold` |
| 13 | `phase2_full_meta.config.ngram_n` |
| 7.3% | `phase2_full_meta.contamination.test.mean_coverage` |
| 2,141,716,480 | `pretrain_summary.tokens` |
| 4.00 | `pretrain_summary.epochs` |
| 8,170 | `pretrain_summary.steps` |
| 262,144 | `pretrain_summary.tokens_per_step` |
| 0.0006 | `ablations.full_model.lr_peak` |
| 6e-05 | `ablations.full_model.lr_min` |
| 14.27 | `pretrain_summary.gpu_hours` |
| 1 | `pretrain_summary.n_resumes` |
| 42,377 | `pretrain_summary.mean_tok_s` |
| 0.9946 | `pretrain_summary.full_val.val_loss` |
| 2.0 | `pretrain_summary.gpu_hours` x 2 GPUs x 70 W / 1000 |
| 70 | NVIDIA T4 board power limit; `docs/decisions.md` ADR-006 |
| 2 | Kaggle T4 x2; `docs/decisions.md` ADR-006 |
| 2.5505 | `eval_100m.test.doc.ppl` |
| 0.3311 | `eval_100m.test.doc.bpb` |
| 2.5500 | `eval_100m.val.doc.ppl` |
| 0.3310 | `eval_100m.val.doc.bpb` |
| 12,587,904 | `scaling.points.0.n_params` |
| 3.7544 | `scaling.points.0.test_ppl` |
| 0.4679 | `scaling.points.0.test_bpb` |
| 0.4750 | `eval_100m.baseline.bpb` |
| 68.5 | `eval_100m.baseline.n_params` |
| 200 | `scaling.points.0.tokens_seen` |
| 50 | `eval_100m.prompts.n` |
| 92% | `eval_100m.generations.summary.greedy.eos_rate` |
| 91% | `eval_100m.generations.summary.sampled_all.eos_rate` |
| 100% | `eval_100m.generations.val_reference.eos_rate` |
| 2.6% | `eval_100m.generations.summary.greedy.rep_4_mean` |
| 1.5% | `eval_100m.generations.summary.sampled_all.rep_4_mean` |
| 0.8% | `eval_100m.generations.val_reference.rep_4_mean` |
| 0.8 | `eval_100m.generations.settings.temperature` |
| 40 | `eval_100m.generations.settings.top_k` |
| 0.95 | `eval_100m.generations.settings.top_p` |
| 201.7 | `quant_files.files.F16.bytes` |
| 107.3 | `quant_files.files.Q8_0.bytes` |
| 61.8 | `quant_files.files.Q4_K_M.bytes` |
| 3.6773 | `quant_quality.perplexity.F16.ppl` |
| 3.6801 | `quant_quality.perplexity.Q8_0.ppl` |
| 3.7157 | `quant_quality.perplexity.Q4_K_M.ppl` |
| 0.0028 | `quant_quality.perplexity.Q8_0.delta_ppl_vs_f16` |
| 0.0384 | `quant_quality.perplexity.Q4_K_M.delta_ppl_vs_f16` |
| 0.000171 | `quant_quality.perplexity.Q8_0.mean_kld` |
| 0.007969 | `quant_quality.perplexity.Q4_K_M.mean_kld` |
| 99.40 | `quant_quality.perplexity.Q8_0.same_top_p_pct` |
| 96.09 | `quant_quality.perplexity.Q4_K_M.same_top_p_pct` |
| 101.8 | `quant_quality.generations.Q8_0.mean_tokens_until_divergence_vs_f16` |
| 24.4 | `quant_quality.generations.Q4_K_M.mean_tokens_until_divergence_vs_f16` |
| 100.00% | `quant_quality.game_P9_AC9.F16.winner_agreement` |
| 99.12% | `quant_quality.game_P9_AC9.Q8_0.winner_agreement` |
| 97.10% | `quant_quality.game_P9_AC9.Q4_K_M.winner_agreement` |
| 98% | `quant_quality.game_P9_AC9.min_agreement` |
| Samsung Galaxy S24 FE | `docs/android.md` |
| s5e9945 | `android_SM-S721B.storybook_ui.getprop.ro.soc.model` |
| 17 | `android_SM-S721B.storybook_ui.getprop.ro.build.version.release` |
| 5 | `android_SM-S721B.storybook_ui.runs.1.profile.n_runs` |
| 2 | `android_SM-S721B.storybook_ui.runs.1.profile.configs.0.threads` |
| 12 | `android_SM-S721B.storybook_ui.runs.1.profile.configs.0.n_prompt_tokens` |
| 1,411 | `android_SM-S721B.storybook_ui.runs.1.profile.configs.0.prefill_tok_s.median` |
| 239.8 | `android_SM-S721B.storybook_ui.runs.1.profile.configs.0.decode_tok_s.median` |
| 1,381 | `android_SM-S721B.storybook_ui.runs.0.profile.configs.0.prefill_tok_s.median` |
| 232.6 | `android_SM-S721B.storybook_ui.runs.0.profile.configs.0.decode_tok_s.median` |
| 2 | `android_SM-S721B.storybook_ui.runs.1.profile.configs.1.threads` |
| 128 | `android_SM-S721B.storybook_ui.runs.1.profile.configs.1.n_prompt_tokens` |
| 818 | `android_SM-S721B.storybook_ui.runs.1.profile.configs.1.prefill_tok_s.median` |
| 191.4 | `android_SM-S721B.storybook_ui.runs.1.profile.configs.1.decode_tok_s.median` |
| 780 | `android_SM-S721B.storybook_ui.runs.0.profile.configs.1.prefill_tok_s.median` |
| 185.7 | `android_SM-S721B.storybook_ui.runs.0.profile.configs.1.decode_tok_s.median` |
| 4 | `android_SM-S721B.storybook_ui.runs.1.profile.configs.2.threads` |
| 12 | `android_SM-S721B.storybook_ui.runs.1.profile.configs.2.n_prompt_tokens` |
| 1,838 | `android_SM-S721B.storybook_ui.runs.1.profile.configs.2.prefill_tok_s.median` |
| 249.9 | `android_SM-S721B.storybook_ui.runs.1.profile.configs.2.decode_tok_s.median` |
| 1,678 | `android_SM-S721B.storybook_ui.runs.0.profile.configs.2.prefill_tok_s.median` |
| 230.3 | `android_SM-S721B.storybook_ui.runs.0.profile.configs.2.decode_tok_s.median` |
| 4 | `android_SM-S721B.storybook_ui.runs.1.profile.configs.3.threads` |
| 128 | `android_SM-S721B.storybook_ui.runs.1.profile.configs.3.n_prompt_tokens` |
| 1,236 | `android_SM-S721B.storybook_ui.runs.1.profile.configs.3.prefill_tok_s.median` |
| 213.0 | `android_SM-S721B.storybook_ui.runs.1.profile.configs.3.decode_tok_s.median` |
| 916 | `android_SM-S721B.storybook_ui.runs.0.profile.configs.3.prefill_tok_s.median` |
| 142.6 | `android_SM-S721B.storybook_ui.runs.0.profile.configs.3.decode_tok_s.median` |
| 33.5 | `android_SM-S721B.storybook_ui.runs.1.profile.conditions.battery_temp_c_start` |
| 37.0 | `android_SM-S721B.storybook_ui.runs.0.profile.conditions.battery_temp_c_start` |
| 248 | `android_SM-S721B.storybook_ui.runs.1.profile.pss_mb.model_loaded_max` |
| 65.0% | `order_check/order_check.transformer.context_rate` |
| 70% | `order_check/order_check.acceptance.thresholds.min_context_rate` |
| 696 | `release_files.files.config.json.bytes` |
| 90f0159599f5d146a516c1a2830fc45f7b11187a81e579523cba44f3eace7523 | `release_files.files.config.json.sha256` |
| 87 | `release_files.files.generation_config.json.bytes` |
| 2f3b29eb698d251e0243b2fbb46aca0b79de7eace6b2eb7674b0fb5bf7a6e3bc | `release_files.files.generation_config.json.sha256` |
| 402,763,616 | `release_files.files.model.safetensors.bytes` |
| 55412355b709473bde85e1738b239a71363939d42a813c9582476fc60502a207 | `release_files.files.model.safetensors.sha256` |
| 81 | `release_files.files.special_tokens_map.json.bytes` |
| 622416ea7a870fd29173724ded966edde73440e2abe3900be72394080e31e9a7 | `release_files.files.special_tokens_map.json.sha256` |
| 553,594 | `release_files.files.tokenizer.json.bytes` |
| 71c981addd874e3972c05e6f985b8c65bca061e5fd18387d00174ac9d747c12a | `release_files.files.tokenizer.json.sha256` |
| 248 | `release_files.files.tokenizer_config.json.bytes` |
| 80f6548f232e0117bed8ecc3b43b1f85668ac428fe97172a3a46eb6cb9d365ca | `release_files.files.tokenizer_config.json.sha256` |
| 201,705,312 | `release_files.files.gguf/edgelm-100m-f16.gguf.bytes` |
| ace4ce1d3bfcec6d037d4e238e35c284b445a4adef7b0fa6cf41b82a3d91b66c | `release_files.files.gguf/edgelm-100m-f16.gguf.sha256` |
| 107,335,904 | `release_files.files.gguf/edgelm-100m-q8_0.gguf.bytes` |
| 04ad807252376873018265d44dde7ad169b8c98a02657e4187888ad8904a6c23 | `release_files.files.gguf/edgelm-100m-q8_0.gguf.sha256` |
| 61,819,616 | `release_files.files.gguf/edgelm-100m-q4_k_m.gguf.bytes` |
| 4163bb7e5b71ba153aa84c54f82a6db72fe2a8b4078b42d0712783263131395f | `release_files.files.gguf/edgelm-100m-q4_k_m.gguf.sha256` |
| 89,680 | `release_files.files.eval/eval_100m.json.bytes` |
| ec539b9220d966fcbbcf2677e87a686f0fb123418869610d9bd71ec5136f5a5b | `release_files.files.eval/eval_100m.json.sha256` |
| 185,049 | `release_files.files.eval/generations_100m.json.bytes` |
| da549ff62c64ef9e00639726fef5b1009fdd0663e5ae6dbef29bc5f9cdd53704 | `release_files.files.eval/generations_100m.json.sha256` |
| 1,761 | `release_files.files.eval/scaling.json.bytes` |
| 35455879accce521996cbbe792109f43cbb7c7a59ba9e549e1860673dfd263e1 | `release_files.files.eval/scaling.json.sha256` |
| 326,384 | `release_files.files.eval/ablations.json.bytes` |
| 3b0de613707e0811bcef9645919d5caa79c192c00e3cafe2363f681d9b467bb4 | `release_files.files.eval/ablations.json.sha256` |
| 4,737 | `release_files.files.eval/pretrain_summary.json.bytes` |
| 8e708c98c32433e8c7181bb74808a466c1370d03d835d6efdaf74266c2cb90b7 | `release_files.files.eval/pretrain_summary.json.sha256` |
| 3,347 | `release_files.files.eval/export_parity.json.bytes` |
| 6dfb6f5701628f625a8f9d4c3a607439e55663d1efc494b3d7c6b088ae4c781c | `release_files.files.eval/export_parity.json.sha256` |
| 593 | `release_files.files.eval/quant_files.json.bytes` |
| 546aaa828b5118cf3b7f1b1e758c187cd41b106eeaf4542f8e4b6dd9f5319427 | `release_files.files.eval/quant_files.json.sha256` |
| 3,627 | `release_files.files.eval/quant_quality.json.bytes` |
| 205bf35ed9fafdf44858638250f121bc1e6054f805c9cac3f0f11d20d61e0902 | `release_files.files.eval/quant_quality.json.sha256` |
| 4,944 | `release_files.files.eval/cpu_bench.json.bytes` |
| aa6c994f93bcbfe440e13355661f0e2bb9b60f435c510a1c49d9f0ab2cdff5fa | `release_files.files.eval/cpu_bench.json.sha256` |
| 3,117 | `release_files.files.eval/relative_scoring.json.bytes` |
| 90b6583a49bdeec5960d789930081bef3aa2bfb846137888cdbb2342ae53fbed | `release_files.files.eval/relative_scoring.json.sha256` |

</details>
