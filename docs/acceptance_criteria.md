# Acceptance criteria registry

The source of truth for criterion wording is `docs/EdgeLM-100M_ROADMAP.md`; this table tracks
status. Update each row when it is verified, and say how (test name, log, results JSON).

Status values: `pending`, `pass`, `fail`, `blocked (reason)`, `manual pending`.

## Phase 1: Project foundation

| ID | Phase | Criterion | Status |
|---|---|---|---|
| P1-AC1 | 1 | `pip install -e .[dev]` succeeds in a clean Python 3.11 venv with CPU torch. | pass (CI run 51546692962 on `26dd8b9`: clean Python 3.11 runner with CPU torch; also passed locally on Python 3.10 without torch) |
| P1-AC2 | 1 | `load_config` rejects unknown keys and wrong types. `config_hash` is stable across key order, changes when a semantic key changes, and stays the same when an excluded key changes. | pass (`tests/test_config.py`, run locally on Python 3.10 and 3.13) |
| P1-AC3 | 1 | CI is green on `main`. | pass (https://github.com/ShivSunder0006/SLM/actions/runs/51546692962, commit `26dd8b9`) |
| P1-AC4 | 1 | The parameter numbers in `architecture_spec.md` equal the values in §1.3. | pass (every number recomputed from the formulas and found in the spec) |
| P1-AC5 | 1 | `git submodule status` shows llama.cpp at the recorded tag commit. | pass (`d5805a3…` = `b13683`, ADR-002) |
| P1-AC6 | 1 | (manual) Kaggle quota accounting for T4 ×2 is verified and recorded in `decisions.md`. | pass (ADR-006: 0 → 0.11 h for a ≥ 0.176 h session, so not charged per GPU) |

## Phase 2: Data engineering

| ID | Phase | Criterion | Status |
|---|---|---|---|
| P2-AC1 | 2 | Running `prepare_data` twice produces byte-identical outputs (SHA-256s equal). | pass: two full Kaggle runs give identical `meta.json`, with all 13 SHA-256s equal (`benchmarks/results/phase2_full_meta.json`, `phase2_full_meta_run2.json`). Two 1% runs were also byte-identical (`phase2_dev_sample_1pct.json`). |
| P2-AC2 | 2 | No exact-duplicate keys cross splits, and no remaining eval story has coverage ≥ 0.8. | pass (full run, `benchmarks/results/phase2_full_meta.json`: the pipeline aborts if a key is in 2 splits; 0 of 27,259 eval stories have coverage >= 0.8, max bin [0.6, 0.7)) |
| P2-AC3 | 2 | `decode(encode(s)) == s` for 100% of 10,000 sampled val stories. | pass (full run: 10,000 of 10,000 val stories round-trip, `benchmarks/results/phase2_full_meta.json`) |
| P2-AC4 | 2 | Vocab size is 8192 and special-token ids are 0, 1, 2; `AutoTokenizer.from_pretrained(dir)` gives the same ids as `tokenizers` on 1,000 stories. | pass (full run: vocab 8192, ids 0/1/2; AutoTokenizer parity 1,000 of 1,000, `benchmarks/results/phase2_full_verify_report.json`) |
| P2-AC5 | 2 | `verify_shards` passes, and the maximum token id is below 8192. | pass (full run: `verify_shards` ok, max token id 8191, `benchmarks/results/phase2_full_verify_report.json`) |
| P2-AC6 | 2 | `meta.json` records that the tokenizer source is the train split only. | pass (`tokenizer.source` = "train split only", 677,376 train stories, `benchmarks/results/phase2_full_meta.json`) |
| P2-AC7 | 2 | `data_card.md` lists measured counts per filter stage, token-length percentiles and token totals. | pass (`docs/data_card.md` rendered from `benchmarks/results/phase2_full_meta.json`; no placeholders) |

## Phase 3: Model implementation

| ID | Phase | Criterion | Status |
|---|---|---|---|
| P3-AC1 | 3 | Analytic parameter count equals the counted count for every config: 100,687,104 (100M tied), 106,978,560 (100M untied), 12,587,904 (pilot). | pass (`tests/test_param_count.py`: analytic == counted on the meta device for 100M tied/untied, MHA-13, pilot, both proxies) |
| P3-AC2 | 3 | FP32 CPU logits parity with HF has max \|Δ\| ≤ 1e-4 for all four tiny variants and all three sequence lengths. The `@slow` 100M case also passes. | pass (Linux CPU, torch 2.16.0, transformers 5.27.1: 4 tiny variants x T in {1,17,128} max \|d\| <= 4.1e-6; `@slow` 100M T=64 max \|d\| = 6.3e-5; `benchmarks/results/phase3_hf_parity.json`) |
| P3-AC3 | 3 | Our state_dict loads into HF with `strict=True`, and HF's state_dict loads into ours. | pass (`test_hf_parity.py`: our state_dict -> HF `strict=True` and HF -> ours `strict=True`, all 4 variants) |
| P3-AC4 | 3 | The causality test passes. | pass (`test_causality`, MHA and GQA) |
| P3-AC5 | 3 | Greedy `generate` matches HF `generate` token-for-token. | pass (`test_greedy_matches_hf_generate`: 32 new tokens, token-for-token) |
| P3-AC6 | 3 | The safetensors round trip is exact, and the tied file has no `lm_head.weight`. | pass (`tests/test_weights_io.py`: exact round trip tied/untied; tied file has no `lm_head.weight`; re-tie verified) |
| P3-AC7 | 3 | The SDPA path equals the naive path (≤ 1e-5). | pass (`test_sdpa_equals_naive`, n_kv_heads 4/2/1: max \|d\| < 1e-5) |
| P3-AC8 | 3 | (`@gpu`, run in Phase 5) The FP16 autocast forward and backward pass is finite. | pass: `test_fp16_autocast_forward_backward_100m` on Kaggle 2× T4 (torch 2.11.0+cu130, Python 3.13.16), `pytest -m gpu`: 1 passed (`benchmarks/results/phase5_kaggle_attempt1.log`). |

## Phase 4: Training engine

| ID | Phase | Criterion | Status |
|---|---|---|---|
| P4-AC1 | 4 | Two-rank gloo DDP keeps parameters identical across ranks at every step. | pass: `tests/test_ddp_cpu.py::test_two_rank_params_identical_after_steps`. Two spawned gloo ranks, grad accum 2, 20 steps; the SHA-256 of all parameters matches on both ranks after every step. |
| P4-AC2 | 4 | Resume equivalence is bit-exact on CPU, including grad accumulation 3 and world size 2. | pass: `tests/test_resume_equivalence.py`. World size 2, grad accum 3, FP32, deterministic algorithms. Running 12 steps straight equals running 6 steps, then a new process group resuming for 6 more (crossing an epoch boundary): `torch.equal` on every parameter and optimizer tensor, identical loss lists and data state. |
| P4-AC3 | 4 | The loader has no repeats within an epoch, full coverage, and a state round trip that continues identically. | pass: `tests/test_loader.py` (no repeats across ranks, coverage of every full block, state round trip across an epoch boundary, epoch rollover, x/y shift). |
| P4-AC4 | 4 | LR endpoints and monotonicity hold. | pass: `tests/test_lr_schedule.py` (warmup endpoints, cosine midpoint, `lr_min` at and after `total_steps`, monotone warmup and decay). |
| P4-AC5 | 4 | Grad-accumulation equivalence holds to ≤ 1e-6. | pass: `tests/test_grad_accum.py`. Accum 4 × micro 2 vs accum 1 × micro 8: same 8 chunks, loss and every gradient within 1e-6 (FP32). |
| P4-AC6 | 4 | Checkpoints are atomic, and incomplete directories are never selected. | pass: `tests/test_checkpoint.py::test_atomic_save_ignores_tmp`. A crash before `COMPLETE`, and a crash while writing `step_N.tmp`, both leave the previous checkpoint as latest; leftovers are pruned. `test_prune_keeps_n` covers pruning. |
| P4-AC7 | 4 | A graceful stop happens at the same step on all ranks, the upload is joined, and the exit code is 0. | pass: `tests/test_ddp_cpu.py::test_graceful_stop_same_step_all_ranks` (rank 0 requests a stop and both ranks stop at step 7; `step_7` is saved, then submitted, then `wait()` joins it). `tests/test_train_cli.py`: `torchrun --nproc_per_node=2 scripts/train.py` exits 0 after a stop and after a resume. |
| P4-AC8 | 4 | A config-hash mismatch on resume is a hard error. | pass: `tests/test_checkpoint.py::test_config_hash_mismatch_raises` and `tests/test_trainer.py::test_resume_config_hash_mismatch_is_hard_error` (`ConfigMismatchError`; with `--allow-config-change` it resumes and logs the change). World-size and data-hash changes are also hard errors. |
| P4-AC9 | 4 | CPU overfit-one-batch reaches loss < 0.05 within 300 steps. | pass: `tests/test_overfit.py`. Loss went from 6.23 to below 0.05 at step 28 of 300 (`benchmarks/results/phase4_cpu_tests.json`). |
| P4-AC10 | 4 | Every required metric key is present in `metrics.jsonl`. | pass: `tests/test_trainer.py::test_metrics_jsonl_has_required_keys` checks all 11 keys (loss, lr, grad_norm, loss_scale, skipped_steps, tokens_seen, tok_per_s, step_time_s, mfu, max_mem_gb, epoch) on every logged step, plus val_loss. |

## Phase 5: Pilot training

| ID | Phase | Criterion | Status |
|---|---|---|---|
| P5-AC1 | 5 | GPU overfit-one-batch reaches loss < 0.1 within 300 steps with FP16 and GradScaler; at most 1% of steps skipped after the first 50; the `@gpu` tests pass. | pass (Kaggle 2×T4, 2026-12-24: loss < 0.1 at step 124, 0% skipped after step 50, `@gpu` 1 passed; `benchmarks/results/phase5_pilot/pilot_summary.json`) |
| P5-AC2 | 5 | Pilot: step-0 loss within ±0.3 of 9.01; final val loss below the Phase 2 train unigram entropy; no loss spike exceeds the EMA by more than 0.5 nats; most of the 10 samples read as English sentences (human check). | pass (step-0 9.0948, final val 1.3654 < 5.8305, max spike 0.072; samples: 10/10 English, user-confirmed; `experiments/scaling/pilot_report.md`) |
| P5-AC3 | 5 | After kill and resume: restarts from the last complete checkpoint step; first post-resume loss within ±0.05 of the pre-kill EMA; LR equals `lr_at(step)`; W&B run id unchanged and data cursor matches. | pass (killed at 1100, resumed from step_1000, Δ 0.0166, LR/run id/cursor match; `phase5_pilot/pilot_summary.json`) |
| P5-AC4 | 5 | `throughput_t4x2.json` covers every sweep point, and the chosen configuration's peak reserved memory is at most 13.5 GB. | pass (16/16 points; chosen world 2, micro_bs 16, compile on, 6.49 GB reserved; `benchmarks/results/throughput_t4x2.json`) |
| P5-AC5 | 5 | The 100M smoke test is finite and its loss decreases. Checkpoint upload time is measured. | pass (100 finite steps, loss 5.977 → 3.710, save 5.04 s, upload 12.9 s; `phase5_pilot/smoke_metrics.jsonl`) |
| P5-AC6 | 5 | At most 3.0 GPU-h are used. | pass (quota meter 0:11 → 1:33: attempt 2 used 1.37 h, the phase ≤ 1.55 h; `experiments/scaling/pilot_report.md`) |

## Phase 6: Architecture ablations

| ID | Phase | Criterion | Status |
|---|---|---|---|
| P6-AC1 | 6 | All six runs complete, or failures are documented, within 4.0 GPU-h. | pass (Kaggle 2×T4, 2026-12-24: 6/6 runs done on the first attempt, no OOM; runtime 1 h 45 m 28 s per Kaggle, `session.json` 1.753 h; `benchmarks/results/phase6_ablations/runs.json`) |
| P6-AC2 | 6 | The GQA and MHA parameter counts match within 0.01%, and the token budgets are identical. | pass (17,308,800 vs 17,308,032, 0.004%; both trained 149,946,368 tokens with the same seed and tokens per step; `benchmarks/results/ablations.json` `matched`) |
| P6-AC3 | 6 | `ablations.json` contains every metric and the three decisions, and `docs/ablation_report.md` is rendered only from that JSON. | pass (`analyze.py` renders the report from the JSON re-read from disk; `test_report_numbers_from_json`; a local re-run reproduced the Kaggle JSON) |
| P6-AC4 | 6 | The final `edgelm_100m.yaml` reflects the decisions, and `decisions.md` has an entry for each. | pass (GQA, tied, LR 6e-4, ctx 512 all kept, so `config_changes: none` and the config is unchanged; ADR-019 has one entry per decision) |
| P6-AC5 | 6 | No test-set data is used anywhere. | pass (training and every decision use train/val only; `analyze.py` and the run cells never open the test split, which a test checks. The notebook's shard-integrity check, cell 4, hashed test.bin and checked its counts, BOS/EOS and token range, which is an integrity check, not an evaluation, as in Phases 2 and 5) |

## Phase 7: Full pretraining

| ID | Phase | Criterion | Status |
|---|---|---|---|
| P7-AC1 | 7 | Training reaches `total_steps` (or the documented early stop at an epoch boundary), and the final checkpoint is `COMPLETE` on the Hub with `verify_checkpoint` passing. | pass (step 8,170 of 8,170 = 2,141,716,480 tokens, stop reason `done`; `step_8170` COMPLETE on the Hub, `verify_checkpoint` ok: `benchmarks/results/phase7_pretrain/verify_B.json`) |
| P7-AC2 | 7 | Every resume passes the continuity checks: step, LR, data cursor, run id, and loss within ±0.05 of the EMA. | pass (1 resume, A→B at step 4,862: all six checks pass, loss 0.0062 from the EMA; `guard_B.json`) |
| P7-AC3 | 7 | No spikes remain unrecovered, and fewer than 0.5% of steps after warmup are skipped. | pass (no spikes; 0 of 7,970 steps after warmup skipped; minimum loss scale 65,536) |
| P7-AC4 | 7 | Final val loss is below the val loss at the end of epoch 1, or the early-stop rule was applied and documented. | pass (final val 1.0057 < 1.1618 at the end of epoch 1; full val 0.9946. A +0.0016 val rise across epoch boundary 3 triggered the rule, applied as written: finish epoch 4 and keep the best-val checkpoint, which is the final one; documented in `docs/training_log.md`) |
| P7-AC5 | 7 | GPU-h used are at most 18 plus any documented contingency. `training_log.md` is complete. | pass (14.27 GPU-h of 18: A 8:38, B 5:38, Kaggle runtimes; quota meter not read before A or after B, see `docs/training_log.md`) |
| P7-AC6 | 7 | `pretrain_summary.json` exists, with every field measured. | pass (`benchmarks/results/pretrain_summary.json`, no null fields) |

## Phase 8: Evaluation

| ID | Phase | Criterion | Status |
|---|---|---|---|
| P8-AC1 | 8 | Two runs produce identical JSON apart from timestamps, on the same GPU type. | pass (2026-12-26, `benchmarks/results/eval_determinism.json`: identical, 0 differences; test run vs val-only rerun on one T4, code `1411ce4`) |
| P8-AC2 | 8 | The test access log shows exactly one test evaluation of the final checkpoint, and all earlier decisions used val. | pass (2026-12-26, `benchmarks/results/test_access_log.json`: one completed, unforced test entry for `step_8170`; the second entry is the pilot, for scaling) |
| P8-AC3 | 8 | `eval_100m.json` includes val and test PPL and BPB (doc protocol), test PPL (llamacpp protocol), generation metrics for each mode, efficiency metrics, and environment and SHA-256 metadata. | pass (2026-12-26, `benchmarks/results/eval_100m.json`, status complete) |
| P8-AC4 | 8 | `error_analysis.md` has at least 60 tagged samples with a count per category, three examples per category, and the per-position loss plot. | pass (2026-12-26, Codex reviewed all 60 samples in `experiments/error_analysis/tags.json`. Verified counts, three examples for each of six categories and the linked PNG in the rendered report. Verified by the project owner the same day.) |
| P8-AC5 | 8 | The unit tests pass, including the uniform-logits PPL test (PPL = V). | pass (2026-12-26, 351 CPU tests pass in `edgelm-dev`) |

## Phase 9: Export and quantization

| ID | Phase | Criterion | Status |
|---|---|---|---|
| P9-AC1 | 9 | HF export logits match EdgeLM with max \|Δ\| ≤ 1e-4 in FP32. | pass (2026-12-26): max \|Δ\| 0.0 on step_8170 (`export_parity.json`) |
| P9-AC2 | 9 | The GGUF metadata assertions all pass. | pass (2026-12-26): 0 mismatches (`export_parity.json`) |
| P9-AC3 | 9 | Tokenizer parity is 100% on 2,000 stories plus the stress strings, including BOS. | pass (2026-12-26): 2,000 test stories + 10 stress strings, 0 mismatches, BOS included |
| P9-AC4 | 9 | F16 logit parity meets all three thresholds: top-1 ≥ 99%, mean KL ≤ 1e-3, max \|Δ\| ≤ 0.1. | pass (2026-12-26): top-1 99.95%, mean KL 9.9e-8, max \|Δ\| 0.0064 (2,048 positions) |
| P9-AC5 | 9 | \|PPL_PyTorch − PPL_GGUF-F16\| / PPL_PyTorch ≤ 0.5% under the llamacpp protocol. | pass (2026-12-26): 3.6772 (PyTorch) vs 3.6773 (GGUF-F16), 5,218 chunks each |
| P9-AC6 | 9 | For Q8_0 and Q4_K_M, `quant_quality.json` stores measured PPL, ΔPPL vs F16, mean KLD, same-top-token %, size and SHA-256, distinct-n, rep-4 and tokens until divergence. | pass (2026-12-26): all measured in `quant_quality.json` |
| P9-AC7 | 9 | `cpu_bench.json` covers 3 formats × 2 thread counts. | pass (2026-12-26): 12 rows (`cpu_bench.json`; Docker on WSL2, ADR-024) |
| P9-AC8 | 9 | `check_llamacpp_pin.py` passes. | pass (2026-12-26) for the submodule and binaries, and the Android CMake check (rerun at the end of Phase 10) |
| P9-AC9 | 9 | On the game-pool contexts (ADR-023: 87 triples, relative scoring), Q8_0 and Q4_K_M pick the same winner as PyTorch FP32 in at least 98% of contexts; mean \|Δ log-odds\| recorded. | **fail** (2026-12-26): Q8_0 99.12% pass, Q4_K_M 97.10% fail (1,827 contexts); ADR-025 ships Q8_0 |

## Phase 10: Android deployment

| ID | Phase | Criterion | Status |
|---|---|---|---|
| P10-AC1 | 10 | `assembleRelease` builds an arm64-v8a APK from a clean checkout on Windows, after the model is staged. | pass (2026-12-26): clean clones of `8646d6b` and `6a8c211` (vendored KleidiAI) built; repo path must be about 20 characters or less |
| P10-AC2 | 10 | `apkanalyzer manifest permissions` lists no `android.permission.INTERNET`. | pass (2026-12-26): only `DYNAMIC_RECEIVER_NOT_EXPORTED_PERMISSION` (final APK read with `aapt2 dump permissions`) |
| P10-AC3 | 10 | In airplane mode, a fresh install goes through the first-run copy with verified SHA-256 and streams generated tokens. A screen recording is saved. | pass (2026-12-26): storybook release APK, no active network, recording kept locally (`android_SM-S721B.json`, `storybook_ui.offline`) |
| P10-AC4 | 10 | Stop halts generation within one token step. The app survives 20 consecutive generations and a screen rotation without crashing. | pass (2026-12-26): 0 extra tokens after Stop, 20 of 20 generations; rotation checked on the storybook debug build |
| P10-AC5 | 10 | An emoji or non-ASCII prompt doesn't crash the app. | pass (2026-12-26): 5 non-ASCII prompts, no crash |
| P10-AC6 | 10 | `android_<device>.json` holds measured prefill and decode tokens/s (median of 5), PSS in MB, APK and model size, device/SoC/OS, and thread count. | pass (2026-12-26): 4 threads, 128-token prompt: decode 213.0 tok/s cooled, 142.6 warm; PSS 247.9 MB (`storybook_ui.runs`) |
| P10-AC7 | 10 | The instrumented test passes on the physical device. | pass (2026-12-26): all four instrumented test classes on SM-S721B, release variant |
| P10-AC8 | 10 | On the 87 pool triples' 1,914 contexts, `scorePair` on the phone gives the same winner sign as the desktop Q8_0 GGUF in at least 98% of the 1,827 clue contexts (ADR-026). | pass (2026-12-26): 98.85% (21 differ) |
| P10-AC9 | 10 | JVM unit tests cover the leak rule, turn order, the 3-turn limit, the winner and draw rule, and that a rejected clue costs no turn (ADR-026). | pass (2026-12-26): 25 unit tests, 0 failures |
| P10-AC10 | 10 | The median time from submitting a clue to the bar moving is recorded over 20 clues; reported, not thresholded (ADR-026). | recorded (2026-12-26): median 31.2 ms cooled, 44.1 ms warm (tabbed interface: 24.9 ms; cause of the difference not settled) |
| P10-AC11 | 10 | 10 complete games, a rotation mid-round and emoji clues run with no crash; the pool asset's SHA-256 is verified (ADR-026). | pass (2026-12-26): 10 of 10 games on release; rotation checked on the storybook debug build |
| P10-AC12 | 10 | The "how it works" note and the ±ln 2 zone are present, and the README reports the Phase 8b failure, ADR-023 and P9-AC9 (ADR-026). | pass (2026-12-27): app part 2026-12-26; the README reports all three |
| P10-AC13 | 10 | The merged manifests of both variants have no `INTERNET` permission after the interface work (ADR-027). | pass (2026-12-26): debug and release |
| P10-AC14 | 10 | With "remove animations" on, every screen works and no information is lost (ADR-027). | pass (2026-12-26): home, story and the start of a game on release; complete games on debug builds |
| P10-AC15 | 10 | The theme's text and ground pairs have a contrast of at least 4.5:1, and every screen is usable at the largest system font size (ADR-027). | pass (2026-12-26): unit test for contrast; screens checked on the phone (the referee text needs scrolling) |

## Phase 11: Portfolio release

| ID | Phase | Criterion | Status |
|---|---|---|---|
| P11-AC1 | 11 | The rendered docs contain no placeholders, and every number has a provenance entry. | pass (2026-12-26): `scripts/render_docs.py` rejects placeholders, missing keys, and typed decimals, percentages and grouped numbers |
| P11-AC2 | 11 | The CI docs check is green. | pass (2026-12-26): `docs-check` green on `addfc56` |
| P11-AC3 | 11 | In a fresh environment, `transformers` loads the model from the Hub and generates, the GGUF runs with `llama-cli`, and the SHA-256s match. | pass (2026-12-27): `benchmarks/results/hub_check.json`, new `python:3.11` container, private Hub revision `3a6fe7d`, 20 files match; run with `llama-completion` instead of `llama-cli` (ADR-028) |
| P11-AC4 | 11 | Every release gate (§8) item is checked off. | pending: only the release tag with green CI is left (2026-12-27). Released `model.safetensors` has the same 137 tensors, bit for bit, as the evaluated checkpoint |
