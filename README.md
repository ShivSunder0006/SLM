# EdgeLM-100M

A 100.7M-parameter language model, trained from scratch on children's stories and running fully offline on an Android phone. It powers a two-team word game and a story writer. The app has no internet permission.

**[Download the model on Hugging Face](https://huggingface.co/shivsunder0006/edgelm-100m)** (safetensors and GGUF, Apache-2.0).

[![Watch the demo video: Tug of Words running offline on a phone](docs/images/demo_thumbnail.png)](docs/demo_video.mp4)

**[Watch the demo](docs/demo_video.mp4)** (100 seconds, with captions): how the game works, step by step, then story mode. Recorded on the phone in airplane mode; waiting time is cut and some moments are paused. AI voice and music made with [ElevenLabs](https://elevenlabs.io).

| Home | Tug of Words | Round result | Story mode |
|---|---|---|---|
| ![Home screen](docs/images/app_home.png) | ![Bears vs Foxes game](docs/images/app_game.png) | ![Round result](docs/images/app_result.png) | ![Story page](docs/images/app_story.png) |

**What this project covers:** data cleaning, a custom tokenizer, a Llama-compatible transformer, resumable training on free Kaggle GPUs, ablations, evaluation, GGUF export and quantization, and an Android app that runs the model through llama.cpp.

## Results at a glance

| | |
|---|---|
| Training | 2.14 billion tokens, 4.0 epochs, 14.3 session hours on 2× T4 |
| Test perplexity, story by story | 2.55 (validation 2.55) |
| Model file in the app | 107.3 MB (Q8_0) |
| Writing speed on a Samsung Galaxy S24 FE | 213 tokens/s cooled, 143 tokens/s warm |
| Memory on the phone, model loaded | 248 MB |

## The game: Tug of Words

Two teams share one phone and one unfinished sentence, such as "Mia filled the ____". Each team has a target word and takes turns writing clue sentences. After each clue, the model compares how likely the two words are to come next, and the rope moves.

**The game did not pass its original test, and it mostly works by word association.** In order:

1. **The feasibility gate failed.** Before building the game I set four criteria. One failed, twice: at least 60 drafted sentences had to start out balanced between the two words. The first draft had 30 of 101, and a rewritten set had 57 of 150. The other three passed both times.
2. **I changed the design after seeing that result.** The game now uses only the 87 sentences already measured as balanced, and it scores the change from the starting position. On that pool the intended word wins 90.0% of the time. Because the sentences and the scoring were chosen after the fact, this is not evidence that the gate passed.
3. **A simple baseline does nearly as well.** With filler sentences between the clue and the blank, the model picks the intended word 81.9% of the time. A word co-occurrence baseline that sees the same clues reaches 74.9%.
4. **The word-order check failed.** This check was fixed before any data existed. The model got 65.0% of contexts right (needed 70%) and both halves of a pair right in 32.5% of items (needed 50%). Clues such as "the cake, not the soup" do not work reliably.

The app's "How it works" note tells players the same thing. Decisions are recorded in [ADR-022, ADR-023 and ADR-026](docs/decisions.md).

## The model

| | |
|---|---|
| Architecture | Decoder-only transformer, Llama-compatible: RMSNorm, RoPE, SwiGLU, grouped-query attention |
| Size | 15 layers, width 768, 12 attention heads, 4 key-value heads |
| Vocabulary and context | 8,192 tokens, 512-token context |
| Data | TinyStories V2 (GPT-4 generated): 2,714,881 training stories, 535.4M tokens |
| Training | FP16 on Kaggle's free 2× T4; one planned resume, no skipped steps |

**Ablations.** Small proxy models (about 17.3M parameters, one seed each) found no detectable difference between grouped-query and full multi-head attention, or between tied and untied embeddings. These are single-seed results at a smaller scale, so they support the defaults rather than prove them. See the [ablation report](docs/ablation_report.md).

## Evaluation

| Test set | Perplexity | Bits per byte |
|---|---|---|
| EdgeLM-100M | 2.5505 | 0.3311 |
| EdgeLM pilot (12.6M, far fewer training tokens) | 3.7544 | 0.4679 |
| TinyStories-33M (published baseline) | not comparable | 0.4750 |

- Training decisions used the validation set only, and the finished model was evaluated once on the test set. The same test stories were used again later to measure the quantized files.
- **The baseline comparison is not clean.** TinyStories-33M may have seen these stories in training, and it uses a different tokenizer, so only bits per byte can be compared.
- The pilot also trained on far fewer tokens, so the gap mixes model size with training length.

The model writes simple, mostly grammatical stories, and it often loses the plot: characters change, events contradict each other, and some stories repeat or stop early. The [error analysis](docs/error_analysis.md) covers 60 tagged samples.

## Quantization

| Format | Size | Perplexity | Same top token as F16 | Same game winner as the original |
|---|---|---|---|---|
| F16 | 201.7 MB | 3.6773 | reference | 100.00% |
| Q8_0 | 107.3 MB | 3.6801 | 99.40% | 99.12% |
| Q4_K_M | 61.8 MB | 3.7157 | 96.09% | 97.10% |

**Q4_K_M failed the game check.** It had to pick the same winner in at least 98% of cases, so the app ships Q8_0 instead. These perplexities use llama.cpp's method, which joins stories together, so they are higher than the story-by-story figures above and can't be compared with them. Full numbers: [quantization report](experiments/quantization/report.md).

## On the phone

Measured on a Samsung Galaxy S24 FE (s5e9945, Android 17), release build, airplane mode, 4 threads, 128-token prompt, median of 5 runs.

| | Cooled | Warm |
|---|---|---|
| Battery temperature at the start | 33.5 °C | 37.0 °C |
| Reading the prompt | 1,236 tokens/s | 916 tokens/s |
| Writing | 213.0 tokens/s | 142.6 tokens/s |
| Clue to rope moving | 31.2 ms | 44.1 ms |

A warm phone is clearly slower, so both runs are shown. The phone and desktop builds agree on the game winner in 98.85% of 1,827 cases. Details: [Android guide](docs/android.md).

## Try it

```bash
git clone --recurse-submodules https://github.com/ShivSunder0006/SLM.git && cd SLM
pip install torch && pip install -e ".[dev]"
pytest -m "not gpu and not llamacpp and not slow"
```

To build the Android app, follow [docs/android.md](docs/android.md). For Python and llama.cpp usage, see the [model card](MODEL_CARD.md).

## Reports

- [Architecture](docs/architecture_spec.md) and [data card](docs/data_card.md)
- [Training log](docs/training_log.md) and [ablation report](docs/ablation_report.md)
- [Evaluation report](docs/evaluation_report.md), [error analysis](docs/error_analysis.md) and [scaling report](experiments/scaling/scaling_report.md)
- [Quantization report](experiments/quantization/report.md) and [Android guide](docs/android.md)
- [Decision records](docs/decisions.md) and [acceptance criteria](docs/acceptance_criteria.md), including the ones that failed

## Licences and credits

- **Code:** [Apache-2.0](LICENSE).
- **Data:** [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) by Eldan and Li, CDLA-Sharing-1.0 as stated on its dataset card.
- **Inference:** [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) and KleidiAI ([notes](third_party/kleidiai/README.md)).
- **Fonts:** Baloo 2 and Nunito, SIL Open Font License.
- Much of the code and documentation was written with AI coding assistants. The game's sentences and clues were drafted by an AI model.

## Number provenance

Rendered by `scripts/render_docs.py`; don't edit this file by hand. Each value comes from the listed key in `benchmarks/results/`, or from the listed fixed source.

<details>
<summary>All rendered values</summary>

| Value | Source |
|---|---|
| 100.7 | `eval_100m.checkpoint.n_params` |
| 2.14 | `pretrain_summary.tokens` |
| 4.0 | `pretrain_summary.epochs` |
| 14.3 | `pretrain_summary.gpu_hours` |
| 2.55 | `eval_100m.test.doc.ppl` |
| 2.55 | `eval_100m.val.doc.ppl` |
| 107.3 | `quant_files.files.Q8_0.bytes` |
| Samsung Galaxy S24 FE | `docs/android.md` |
| 213 | `android_SM-S721B.storybook_ui.runs.1.profile.configs.3.decode_tok_s.median` |
| 143 | `android_SM-S721B.storybook_ui.runs.0.profile.configs.3.decode_tok_s.median` |
| 248 | `android_SM-S721B.storybook_ui.runs.1.profile.pss_mb.model_loaded_max` |
| 60 | `phase8b_run2/steering_feasibility.acceptance.thresholds.min_balanced` |
| 30 | `phase8b_run1/steering_feasibility.transformer.n_balanced` |
| 101 | `phase8b_run1/steering_feasibility.transformer.n_triples` |
| 57 | `phase8b_run2/steering_feasibility.transformer.n_balanced` |
| 150 | `phase8b_run2/steering_feasibility.transformer.n_triples` |
| 87 | `relative_scoring.n_pool` |
| 90.0% | `relative_scoring.scorers.transformer.relative.win_rate` |
| 81.9% | `phase8b_run2/steering_feasibility.transformer.far_win_rate` |
| 74.9% | `phase8b_run2/steering_feasibility.supplementary_assoc.on_transformer_balanced.far_win_rate` |
| 65.0% | `order_check/order_check.transformer.context_rate` |
| 70% | `order_check/order_check.acceptance.thresholds.min_context_rate` |
| 32.5% | `order_check/order_check.transformer.item_rate` |
| 50% | `order_check/order_check.acceptance.thresholds.min_item_rate` |
| 15 | `eval_100m.checkpoint.model.n_layers` |
| 768 | `eval_100m.checkpoint.model.d_model` |
| 12 | `eval_100m.checkpoint.model.n_heads` |
| 4 | `eval_100m.checkpoint.model.n_kv_heads` |
| 8,192 | `phase2_full_meta.vocab_size` |
| 512 | `eval_100m.checkpoint.model.max_seq_len` |
| 2,714,881 | `phase2_full_meta.splits.train.n_docs` |
| 535.4 | `phase2_full_meta.splits.train.n_tokens` |
| 17.3 | `ablations.runs.gqa.params` |
| 2.5505 | `eval_100m.test.doc.ppl` |
| 0.3311 | `eval_100m.test.doc.bpb` |
| 12.6 | `scaling.points.0.n_params` |
| 3.7544 | `scaling.points.0.test_ppl` |
| 0.4679 | `scaling.points.0.test_bpb` |
| 0.4750 | `eval_100m.baseline.bpb` |
| 201.7 | `quant_files.files.F16.bytes` |
| 3.6773 | `quant_quality.perplexity.F16.ppl` |
| 100.00% | `quant_quality.game_P9_AC9.F16.winner_agreement` |
| 3.6801 | `quant_quality.perplexity.Q8_0.ppl` |
| 99.40 | `quant_quality.perplexity.Q8_0.same_top_p_pct` |
| 99.12% | `quant_quality.game_P9_AC9.Q8_0.winner_agreement` |
| 61.8 | `quant_files.files.Q4_K_M.bytes` |
| 3.7157 | `quant_quality.perplexity.Q4_K_M.ppl` |
| 96.09 | `quant_quality.perplexity.Q4_K_M.same_top_p_pct` |
| 97.10% | `quant_quality.game_P9_AC9.Q4_K_M.winner_agreement` |
| 98% | `quant_quality.game_P9_AC9.min_agreement` |
| s5e9945 | `android_SM-S721B.storybook_ui.getprop.ro.soc.model` |
| 17 | `android_SM-S721B.storybook_ui.getprop.ro.build.version.release` |
| 4 | `android_SM-S721B.storybook_ui.runs.1.profile.configs.3.threads` |
| 128 | `android_SM-S721B.storybook_ui.runs.1.profile.configs.3.n_prompt_tokens` |
| 5 | `android_SM-S721B.storybook_ui.runs.1.profile.n_runs` |
| 33.5 | `android_SM-S721B.storybook_ui.runs.1.profile.conditions.battery_temp_c_start` |
| 37.0 | `android_SM-S721B.storybook_ui.runs.0.profile.conditions.battery_temp_c_start` |
| 1,236 | `android_SM-S721B.storybook_ui.runs.1.profile.configs.3.prefill_tok_s.median` |
| 916 | `android_SM-S721B.storybook_ui.runs.0.profile.configs.3.prefill_tok_s.median` |
| 213.0 | `android_SM-S721B.storybook_ui.runs.1.profile.configs.3.decode_tok_s.median` |
| 142.6 | `android_SM-S721B.storybook_ui.runs.0.profile.configs.3.decode_tok_s.median` |
| 31.2 | `android_SM-S721B.storybook_ui.runs.1.clue_latency.median_ms` |
| 44.1 | `android_SM-S721B.storybook_ui.runs.0.clue_latency.median_ms` |
| 98.85% | `android_SM-S721B.storybook_ui.scoring_parity.winner_agreement` |
| 1,827 | `android_SM-S721B.storybook_ui.scoring_parity.n_clue_contexts` |

</details>
