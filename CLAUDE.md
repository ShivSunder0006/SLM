# EdgeLM-100M

This project is a ~100M-parameter decoder-only Transformer with a Llama-compatible architecture (RMSNorm, RoPE, SwiGLU, GQA). It is pretrained from scratch on **TinyStories** for short-story generation, exported to GGUF, quantized with llama.cpp, and run **fully offline on Android**. It's a portfolio project: correctness and honest reporting matter more than speed.

**The plan is in `docs/EdgeLM-100M_ROADMAP.md`.** Work goes phase by phase, Phases 1–11. Before starting work, read the roadmap section for the current phase: Goal, Files, Coding-agent prompt and Acceptance criteria. Don't implement anything outside that phase.

## Current status
- Phase: **all 11 phases complete**.
- Last completed: **Phase 11, Portfolio release** (2026-12-27, tag `v1.0` = `151a4b2`). P11-AC1 to AC4 pass.
  - `README.md` and `MODEL_CARD.md` are rendered: edit `docs/templates/*.j2`, then run `scripts/render_docs.py` (CI job `docs-check` compares them).
  - Hub repo `shivsunder0006/edgelm-100m`, weights Apache-2.0 (ADR-028), tested while private at revision `3a6fe7d` (`benchmarks/results/hub_check.json`, `scripts/check_hub_release.sh`). The owner changes its visibility. A changed model card must be uploaded again with `scripts/publish_hf.py`. The checkpoint repo stays private.
- Phase 10, Android app (2026-12-26). P10-AC1 to AC15 pass or are recorded (AC10 has no threshold). Statuses in `docs/acceptance_criteria.md`, write-up in `docs/android.md`, results in `benchmarks/results/android_SM-S721B.json`: `storybook_ui` is the shipped ADR-027 interface; the top-level sections are the earlier tabbed one. Don't mix them in one table.
  - The app ships **one model file, Q8_0** (ADR-025; `edgelm-100m-q8_0.gguf`, sha `04ad8072…`) for story continuation and Tug of Words (87-triple `game_pool.jsonl`, relative scoring).
  - Speed depends on phone temperature. 4 threads, 128-token prompt: decode 213.0 tok/s cooled, 142.6 warm (started at 37 °C, thermal status still 0). Report both. Clue latency is 31.2 ms cooled, 44.1 warm, 24.9 tabbed; the cause of the remaining difference is not settled.
  - Speed and latency were measured on `8646d6b` (KleidiAI downloaded). AC3, AC8 and a clean build passed on `6a8c211` (KleidiAI vendored in `third_party/kleidiai/`).
  - Windows builds need a short repo path (about 20 characters at most). Never build in a worktree whose `third_party/llama.cpp` is a junction.
- Phase 9, Export and quantization (2026-12-26): P9-AC1 to AC8 pass; **P9-AC9 fails for Q4_K_M** (97.10% < 98%; Q8_0 99.12%). Built and run in `edgelm-dev` Docker (ADR-024): `scripts/build_llamacpp.sh` → `build/llamacpp/bin` (+ `edgelm-logits` harness from `tools/edgelm_logits/`), converter venv `/opt/llamaconv`, `benchmarks/llamacpp_bench.py`, report `experiments/quantization/report.md`. F16 PPL 3.6773 vs PyTorch 3.6772; Q8_0 PPL 3.6801, Q4_K_M 3.7157. Local copies (gitignored): `build/ckpt_100m/step_8170`, `data/full/{tokenizer,test.txt}` (Kaggle CLI 2.x in the container; the KGAT token needs it).
- Phase 8b/8c (Tug of Words, ADR-022/023): 8b **failed** AC1 (run 2: 57 balanced of 150; AC2–AC4 passed). ADR-023 keeps the game with an 87-triple curated pool (`benchmarks/steering/game_pool.jsonl`) and relative scoring (post hoc; `benchmarks/results/relative_scoring.json`). The pre-registered word-order check **failed** (P8c-AC1 65.0% < 70%, AC2 32.5% < 50%; `benchmarks/results/order_check/`). README must say the steering is mostly word association (clue-aware baseline 74.9% vs transformer 81.9% far-win) and must not claim the model reads word order or negation.
- Last completed: **Phase 8, Evaluation**. P8-AC1 to AC5 pass (2026-12-26, tag `eval-results-v1`). Tags: drafted by Claude, revised by Codex, verified by the owner (all 60 samples, the examples per category, the loss plot).
  - Run: one T4 (Accelerator T4 ×2, one GPU used), code `1411ce4`, not `eval-v1` (`23ae0e6`, never run): `1411ce4` saves the test results and closes the access-log entry straight after the test section. Interactive session, 0.79 h; the quota meter was not read. Results: `benchmarks/results/eval_100m.json`, `generations_100m.json`, `scaling.json`, `eval_determinism.json`, `test_access_log.json`; raw bundle in `benchmarks/results/phase8_eval/`. Rendered: `docs/evaluation_report.md`, `docs/error_analysis.md`, `experiments/scaling/scaling_report.md`.
  - Test evaluated once for `step_8170` (one access-log entry, not forced). Test doc PPL 2.5505, BPB 0.3311; val doc PPL 2.5500. Test llama.cpp-protocol PPL 3.6772 (stories joined without BOS/EOS: not comparable with doc). Baseline TinyStories-33M test BPB 0.4750 (contamination label). Pilot test PPL 3.7544 (scaling, confounded). Efficiency: prefill 19,992 tok/s; report allocated memory (0.68 GB), since reserved (14.47 GB) holds the earlier scoring's cache.
  - Claude drafted the tags and Codex reviewed them against the full continuations. The reviewed `experiments/error_analysis/tags.json` records 34/60 without a tagged error, 9 logical contradictions, 8 entity inconsistencies, 6 abrupt endings, 5 repetition loops, 3 ignored prompts and 3 grammar errors. Categories can overlap.
  - ADR-021: doc protocol in FP32 (sliding window 512/256; BPB from token byte lengths); llama.cpp protocol mirrors `perplexity.cpp` b13683 lines 442-654 and assumes `add_bos` (Phase 9 confirms). The test split is evaluated once: `evaluate.py --split test` logs a `started` entry first and refuses a repeat without `--force-retest`. P8-AC1 = the test run vs a val-only rerun on shared sections. Prompts: `benchmarks/prompts/story_prompts.jsonl` (25 handwritten + 25 val first sentences; the recomputed split matched Phase 2's counts exactly; none occurs in a test story). Scaling has 2 points (pilot + 100M): the Phase 6 proxy checkpoints were deleted. The 60 tagged samples are seed 0 × 50 prompts + seed 1 × prompts 1-10; Claude tags them.
- Phase 7, Full pretraining: P7-AC1 to AC6 pass (2026-12-26, tag `pretrain-v1`, two Kaggle sessions). Final checkpoint `step_8170` (2,141,716,480 tokens, 3.9999 epochs) in the private Hub repo `shivsunder0006/edgelm-100m-ckpt`, verified. Fixed-batch val 1.0057 (best = final); full val 0.9946, ppl 2.704. Results: `benchmarks/results/pretrain_summary.json`, `pretrain_samples.json`, raw outputs in `benchmarks/results/phase7_pretrain/`, `docs/training_log.md`.
  - Sessions: A 0→4,862 (8.6 h cap, 41,489 tok/s median, 7.9% under the Phase 5 sweep), B 4,862→8,170 (43,809 tok/s); one resume, all continuity checks pass; no spikes, no skipped steps. GPU-h 14.27 (Kaggle runtimes 8:38 + 5:38); the quota meter read 11:58 used after A, and was not read before A or after B.
  - Epoch boundary 3: val +0.0016 (1.0204 → 1.0221) triggered the warn-only rule; applied as written (finish epoch 4, keep best-val = final). `early_stop_rule_triggered` is true in the summary.
  - ADR-020: token budget = the formula's 4-epoch cap, 8,170 steps = 2,141,716,480 tokens (this replaces the "2–3 epochs" estimate below); config hash `59f8679b…`; `log_every` 1. `scripts/pretrain_guard.py` SIGKILLs a session on the roadmap's kill criteria (resume continuity, step-0 loss, loss scale < 1, persistent NaN, unrecovered spike) and warns on throughput and epoch-boundary val rises. Full-val loss via `scripts/eval_val_loss.py` (packed chunks, not Phase 8's protocol).
- Phase 6, Architecture ablations: P6-AC1 to AC5 pass on Kaggle 2× T4 (2026-12-24, tag `ablations-v1`): `benchmarks/results/ablations.json`, `docs/ablation_report.md`, raw outputs in `benchmarks/results/phase6_ablations/`. All defaults kept (ADR-019): GQA (MHA advantage −0.0049 vs 0.02), tied (untied −0.0088 vs 0.03), peak LR 6e-4 (all probes stable; 1.2e-3 worse), ctx 512. `configs/edgelm_100m.yaml` unchanged. Kaggle runtime 1 h 45 m 28 s; the quota-meter reading was not recorded.
  - ADR-018: instability checks count only steps after warmup (pre-registered).
- Phase 5, Pilot training: P5-AC1 to AC6 pass (attempt 2, 2026-12-24): `benchmarks/results/phase5_pilot/`, `benchmarks/results/throughput_t4x2.json`, `experiments/scaling/pilot_report.md`. Quota went from 0:11 to 1:33, so attempt 2 cost 1.37 GPU-h (phase ≤ 1.55 of the 3.0 budget). `configs/edgelm_100m.yaml` has micro_bs 16, grad_accum 16, compile on (ADR-017).
- Still open from earlier phases: none. P3-AC8 passed on the Kaggle T4 (pilot attempt 1).
- Pilot attempt 1 (2026-12-24) stopped after about 1 min, most likely because the dataset was not attached: attempt 2 found it at the ADR-012 path.
- Notes:
  - Repo: https://github.com/ShivSunder0006/SLM
  - Phase 5 results (ADR-017): the 100M at world 2, micro_bs 16, compile on runs at 45,280 tok/s with 6.49 GB reserved (sweep); the smoke test reached 43,998 tok/s by step 100. Eager mode is 29,846 tok/s. SDPA uses EFFICIENT_ATTENTION. The token-budget formula hits the 4-epoch cap (2,141,791,360 tokens), which disagrees with "2–3 epochs" below; Phase 7 decides. After a crash, W&B drops the replayed steps (metrics.jsonl keeps them).
  - Phase 5 (ADR-016): the sweep runs one torchrun process per point; `benchmarks/kill_resume.py` SIGKILLs the whole process tree at step 1100; `benchmarks/pilot_checks.py` turns the logs into `pilot_summary.json` (P5-AC1..5); the pilot uses `log_every: 1`.
  - Phase 4: the trainer is `scripts/train.py` (`--resume auto`, `--stop-after-steps`, `--no-wandb`); ADR-015 has the design notes. CPU smoke: `tests/fixtures/make_tiny_shards.py` + torchrun with gloo. Checkpoints are `ckpt_dir/step_N/` with a `COMPLETE` marker; `metrics.jsonl` is the source of truth. A config-hash, world-size or data change on resume is a hard error unless `--allow-config-change` is given. `max_session_hours` counts from Trainer start.
  - Phase 3: HF parity is max |Δlogit| ≤ 4.1e-6 on the tiny variants and 6.3e-5 on the 100M (`benchmarks/results/phase3_hf_parity.json`). `transformers==5.27.1` is pinned in `[dev]` for Python 3.11+ (ADR-013).
  - Torch tests locally: use the Docker container `edgelm-dev` (python:3.11 with CPU torch, repo mounted at `/repo`, `PYTHONPATH=/repo/src`). From Git Bash, set `MSYS_NO_PATHCONV=1` first.
  - Phase 2 passes in full: P2-AC1 holds, since a second full Kaggle run (`phase2_full_meta_run2.json`) matched the first byte for byte.
  - Phase 2 full run (Kaggle CPU): `benchmarks/results/phase2_full_meta.json` and `phase2_full_verify_report.json`; `docs/data_card.md` is rendered from them. Train has 535,447,840 tokens (2,714,881 docs); val 2,717,811; test 2,671,990. Doc length p99 = 559 tokens, above the 512 context, so Phase 4 packing must handle docs longer than the context. Train unigram entropy is 5.8305 nats, the pilot's sanity bound.
  - Kaggle Dataset `edgelm-tinystories-v1` mounts at `/kaggle/input/datasets/shivsunder06/edgelm-tinystories-v1/out/` (ADR-012); `data.data_dir` in both training configs points there.
  - Data source pinned at `f54c09fd…` (ADR-007, CDLA-Sharing-1.0). `tokenizers` pinned below 1.0 (ADR-008).
  - Raw TinyStories files are in `data/raw/` locally (gitignored).
  - Kaggle (ADR-006): Python 3.13.16, torch 2.11.0+cu130, 2× T4 (70 W cap), 19.5 GiB free in `/kaggle/working`. T4 ×2 is not charged per GPU: the Phase 5 pilot billed 1.37 quota-h for a 1.32 h session. Quota used this week: 11:58 of 30 h after Phase 7 Session A, plus Session B (runtime 5:38; meter not read), so about 17:36 [ESTIMATE].
  - CI tests on Python 3.11, but Kaggle runs 3.13. Adding 3.13 to the CI matrix is an open suggestion, not done.
  - llama.cpp is pinned at `b13683` (`d5805a3`).
  - Local machine: CPython 3.10.0 and pytest 9.2.0 are incompatible (a 3.10.0 dataclass slots bug), so the local `.venv` uses `pytest<9.2`. Local torch is blocked by an Application Control policy, so torch tests skip on the Windows venv (run them in `edgelm-dev` instead).

Update this block at the end of each phase.

## Decisions already made (don't reopen)
- **Compute: Kaggle only**, on 2× NVIDIA T4. Don't propose paid GPUs, IndiaAI compute, Colab-first or H100/BF16 paths. Colab is backup only.
- **Repo root: `C:\Slm`.** Where the roadmap says `C:\dev\EdgeLM-100M`, read it as `C:\Slm`.
- **Dataset:** TinyStories V2-GPT4. The specialization is short-story generation.
- **Architecture (100M):**
  - vocab 8192, d_model 768, 15 layers, 12 heads (head_dim 64), 4 KV heads, SwiGLU ffn 2048, ctx 512.
  - rope_theta 10000, norm_eps 1e-5, tied embeddings, no bias, no dropout.
  - Params: 100,687,104 tied / 106,978,560 untied.
  - The MHA fallback (if Phase 6 rejects GQA) is 13 layers: 98,324,736 tied.
- **Pilot:** d384 L6 H6 KV2 ffn1024, 12,587,904 params.
- **Ablation proxies:** d384, H6, ffn1024.
  - GQA L9/KV2: 17,308,800 params.
  - MHA L8/KV6: 17,308,032 params.
- **Token budget:** 2–3 epochs, set from the throughput measured in the pilot. That's `min(4 epochs, 0.85 × tok/s × 16.5 h)`.

## Hard constraints
- **T4:** FP16 autocast + GradScaler. **Never BF16.** No FlashAttention-2. Use `torch.nn.functional.scaled_dot_product_attention` only. **No custom CUDA or Triton kernels.** `torch.compile` is an optional flag, off by default.
- **Kaggle:**
  - ~30 GPU-h/week; sessions cap at ~12 h and can die without warning.
  - Training runs as a script via `torchrun --standalone --nproc_per_node=2`, launched from a notebook cell. Never use in-notebook multiprocessing.
  - Checkpoint atomically every ~30 min to `/kaggle/working`, and upload each checkpoint to a private HF Hub repo.
  - Resume must restore the model, optimizer, scaler, step, RNG state for every rank, and the data position.
- **GPU budget (hours):** pilot 3, ablations 4, full pretrain 18, eval 2, contingency 3. Total 30.
- **Data hygiene:**
  - Every decision uses the **val** split.
  - The **test** split is evaluated once, in Phase 8, and that evaluation is logged.
  - The tokenizer is trained on train only.

## Honesty rule (critical)
- Never state a measured number (throughput, loss, perplexity, latency, file size) as fact unless it comes from `benchmarks/results/*.json` or a log.
- Label guesses `[ESTIMATE]` and show the reasoning. Use `[TO MEASURE]` placeholders for results not yet measured.
- The README and MODEL_CARD are rendered from results JSON (Phase 11). They must never contain placeholders.

## Code conventions
- The Python package is in `src/edgelm/{data,tokenizer,model,training,evaluation,inference,export,utils}/`. Install with `pip install -e .[dev]`. On Kaggle, add `--no-deps`, since Kaggle provides torch.
- Configs are strict YAML in `configs/`, loaded into dataclasses. Unknown keys are errors. `config_hash` excludes paths, logging and `max_session_hours`.
- **Module names must match HF Llama exactly**:
  - `model.embed_tokens`
  - `model.layers.{i}.self_attn.{q,k,v,o}_proj`
  - `model.layers.{i}.mlp.{gate,up,down}_proj`
  - `input_layernorm`, `post_attention_layernorm`, `model.norm`, `lm_head`
- **RoPE uses the HF `rotate_half` convention**, not the interleaved one.
- **Tokenizer:**
  - Byte-level BPE with `ByteLevel(add_prefix_space=False, use_regex=True)`, the GPT-2 regex, and **no normalizer**. llama.cpp compatibility depends on this.
  - Special tokens: `<|bos|>`=0, `<|eos|>`=1, `<|pad|>`=2.
  - Documents are `[BOS] story [EOS]`. BOS comes from the post-processor; the data pipeline appends EOS.
- **Shards:** uint16 memmaps (`train.bin`, `val.bin`, `test.bin`), `*_doc_offsets.npy` and `meta.json`.
- **Weights:** safetensors. When embeddings are tied, drop `lm_head.weight` on save and re-tie on load.
- **llama.cpp:** a git submodule at `third_party/llama.cpp`, pinned to one release tag. The converter, quantizer, desktop benchmarks and Android build all use the same commit. Never edit the submodule; use wrapper scripts instead (for example, `scripts/convert_with_edgelm_pretok.py` for the pre-tokenizer hash).
- **Android:** Kotlin + Jetpack Compose, NDK + JNI, arm64-v8a only. Build native code in Release for all variants. **No INTERNET permission.** The UI is story continuation and the Tug of Words game (ADR-022), never chat.

## Testing
- Use pytest. CI is CPU-only and runs `pytest -m "not gpu and not llamacpp and not slow"`.
- Markers: `gpu` (needs CUDA), `llamacpp` (needs built llama.cpp binaries), `slow`.
- Tests never use the network. Mock `HfApi` and use synthetic data fixtures.
- Key gates:
  - HF logits parity: max |Δ| ≤ 1e-4, FP32.
  - Bit-exact CPU resume equivalence.
  - 100% tokenizer parity with `llama-tokenize`.
  - GGUF-F16 logits: top-1 ≥ 99%, mean KL ≤ 1e-3, max |Δ| ≤ 0.1.

## Environment
- Dev machine: Windows 11. Use PowerShell for scripts (`.ps1`) or Python.
- Secrets: `HF_TOKEN` and `WANDB_API_KEY` are stored only in Kaggle Secrets or environment variables. Never put them in code, notebooks or commits.
- Git: commit or push only when asked.
