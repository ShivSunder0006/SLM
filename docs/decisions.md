# Decision log (ADR-style)

Each entry records one decision: context, decision and consequences. Append new entries; don't
rewrite old ones. When a decision is reversed, add a new entry that supersedes the old one.

---

## ADR-001: Package layout `src/edgelm/` (2026-12-24, Phase 1)

**Context.** The brief puts code under `src/{data,model,...}`. A src-layout package needs a real
package name; `import src.model` is fragile and collides with other projects.

**Decision.** Code lives in `src/edgelm/{data,tokenizer,model,training,evaluation,inference,export,utils}/`,
installed with `pip install -e .[dev]`. Everything else follows the brief's repo structure.

**Consequences.** Imports are `from edgelm.utils.config import load_config`. Scripts and notebooks
must install the package first (on Kaggle: `pip install -e . --no-deps`).

---

## ADR-002: llama.cpp pinned as a submodule at `b13683` (2026-12-24, Phase 1)

**Context.** The converter, quantizer, desktop benchmarks and Android build must all use the same
llama.cpp code, or tokenizer and GGUF behavior can drift.

**Decision.** `third_party/llama.cpp` is a git submodule of `https://github.com/ggml-org/llama.cpp`,
pinned to the latest release tag at setup time:

| Field | Value |
|---|---|
| Tag | `b13683` |
| Commit | `d5805a310531ead22814f7be4c148252bb0bcb4b` |
| Commit date | 2026-12-23 |
| Commit subject | `opencl : fix remaining warm program cache misses (#35699)` |

**Consequences.** The submodule is never edited; behavior changes go in wrapper scripts (for example
`scripts/convert_with_edgelm_pretok.py` in Phase 9). Bumping the pin needs a new ADR and a re-run of
the tokenizer-parity and GGUF-parity gates. CI checks out without submodules, so it never needs llama.cpp.

---

## ADR-003: torch is not a declared dependency (2026-12-24, Phase 1)

**Context.** Kaggle images ship a CUDA build of torch. Letting pip resolve torch from
`pyproject.toml` could replace it with an incompatible wheel.

**Decision.** `pyproject.toml` doesn't list torch. On Kaggle, install with
`pip install -e . --no-deps`. CI installs the CPU wheel explicitly from
`https://download.pytorch.org/whl/cpu` before `pip install -e .[dev]`. Code imports torch lazily
where practical (`edgelm.utils.seed`), so `import edgelm` works without torch.

**Consequences.** The torch version is whatever Kaggle provides; ADR-006 records it. If it is
older than 2.3, Phase 3 uses `torch.backends.cuda` flags instead of
`torch.nn.attention.sdpa_kernel`.

---

## ADR-004: Repo root `C:\Slm`; roadmap file name kept (2026-12-24, Phase 1)

**Context.** The roadmap says `C:\dev\EdgeLM-100M` and lists the roadmap as `docs/ROADMAP.md`.

**Decision.**
- The repo root is `C:\Slm`. It has no spaces and is short, so it meets the same NDK/CMake and
  path-length goals.
- The roadmap stays at `docs/EdgeLM-100M_ROADMAP.md`, where `CLAUDE.md` points.

**Consequences.** Read `C:\dev\EdgeLM-100M` and `docs/ROADMAP.md` in the roadmap as these paths.

---

## ADR-005: YAML 1.2-style float parsing in configs (2026-12-24, Phase 1)

**Context.** PyYAML implements YAML 1.1, where a float needs a dot: `yaml.safe_load("6e-4")`
returns the **string** `'6e-4'` (checked locally with PyYAML 6.0.3). Strict type checking would
then reject `lr_peak: 6e-4` and the override `train.lr_peak=3e-4`.

**Decision.** `edgelm.utils.config` loads YAML with a `SafeLoader` subclass that adds a YAML
1.2-style float resolver. It is used for both files and override values. Config files still write
floats with a dot (`6.0e-4`) so they load identically with plain `yaml.safe_load`.

**Consequences.** `6e-4`, `1e-8` and `1.0e-5` all parse as floats. No arbitrary-object loading,
because it is still a SafeLoader.

---

## ADR-006: Kaggle environment and T4 ×2 quota accounting (Phase 1, P1-AC6, manual)

**Context.** The 30 GPU-h budget assumes Kaggle charges quota per session-hour, not per GPU.
If T4 ×2 is charged at 2×, the plan breaks (roadmap §0, item 10).

**Procedure.**
1. Start a Kaggle notebook with Accelerator **GPU T4 ×2**, and note the quota meter before.
2. Run `!python scripts/check_env.py` (after cloning the repo and `pip install -e . --no-deps`).
3. Stop the session after about 10 minutes and note the quota meter after.

**Result.** The environment is from `check_env.py` and `nvidia-smi` output in a GPU T4 ×2
session on 2026-12-24. The user read the quota off the Kaggle GPU quota meter before and after.

| Field | Value |
|---|---|
| Date | 2026-12-24 |
| Kaggle Python version | 3.13.16 (Linux 6.18.67+, glibc 2.39) |
| Kaggle torch version | 2.11.0+cu130 |
| CUDA / cuDNN | torch CUDA build 13.0; cuDNN 92700 (9.27.0); driver 580.178.04 |
| GPUs reported | 2 × Tesla T4, 14.56 GiB each, sm75 (`nvidia-smi`: 15,360 MiB, 70 W power cap, both idle at P8) |
| Free disk at `/kaggle/working` | 19.50 GiB of 19.52 GiB |
| Library versions | numpy 2.1.3, tokenizers 0.23.3, safetensors 0.8.0, wandb 0.28.1, huggingface_hub 1.33.0, pyyaml 6.0.3 |
| Session wall time | At least 08:40:14 (`nvidia-smi`) to 08:50:47 (end of the 600 s busy cell), Kaggle container clock, so ≥ 10.5 min (≥ 0.176 h). Exact session start/stop not recorded. |
| Quota consumed | 0 h before → 0.11 h after (user's reading of the Kaggle meter) |
| Accounting: per session-hour or per GPU-hour? | **Not per GPU.** Per-GPU charging would have consumed ≥ 0.35 h (2 × 0.176 h); the meter showed 0.11 h. |

**Notes from the environment.**
- torch 2.11 is at least 2.3, so Phase 3 can use `torch.nn.attention.sdpa_kernel` (no fallback needed).
- Kaggle runs Python **3.13**, while CI runs 3.11. A CI matrix with 3.13 would cover the runtime that
  actually trains (not done yet).
- `/kaggle/working` has about 19.5 GiB free. A 100M checkpoint is about 1.21 GB (roadmap §0, item 4),
  so `keep_local_ckpts: 2` fits easily.

**Decision.** T4 ×2 is not charged at 2×. Keep the 2× T4 DDP plan and the 30 GPU-h budget of §5
unchanged. For budgeting, count **1 quota-hour per session wall-clock hour**.

**Caveat.** 0.11 h is *below* the ≥ 0.176 h of observed session time. Possible reasons: the meter
lagged when it was read, billing starts later than the session, or rounding. The 1×-wall-time rule
above is the conservative choice. Re-check against the meter after the first long session
(the Phase 5 pilot).

**Update (2026-12-24, Phase 5 pilot).** The user read the meter as `0:11 / 30 hrs` before pilot attempt 2 and `1:33 / 30 hrs` after it. The meter shows hours:minutes. Attempt 2 cost 1:22 = 1.37 quota-h for 1.323 h from cell 1 to the end (`benchmarks/results/phase5_pilot/session.json`). Session startup before cell 1 is most likely the gap [ESTIMATE]. That confirms 1 quota-hour per session-hour on T4 ×2. The Phase 1 reading recorded above as "0.11 h" was most likely `0:11` (0.18 h). That matches the ≥ 0.176 h of observed session time and would explain the caveat [inference, not re-measured].

---

## ADR-007: TinyStories source pinned; license recorded (2026-12-24, Phase 2)

**Context.** The roadmap requires a pinned dataset revision and a recorded license.

**Decision.** `configs/data_tinystories.yaml` pins `roneneldan/TinyStories` at commit
`f54c09fd23315a6f9c86f9dc80f725de7d8f9c64` (the HF API's `sha` on 2026-12-24; repo last modified
2024-08-12). `download_raw` refuses anything that isn't a full 40-hex commit sha, `PIN_ME` included.
The HF API reports the license as **`cdla-sharing-1.0`** (CDLA-Sharing-1.0).

| File | Size (bytes) | SHA-256 (HF LFS oid; matched after download) |
|---|---|---|
| `TinyStoriesV2-GPT4-train.txt` | 2,227,753,162 | `6418d412de72888f52b5142c761ac21a582f7d1166f0bfbdb5f03ccfdec90443` |
| `TinyStoriesV2-GPT4-valid.txt` | 22,502,601 | `6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d` |

**Consequences.** CDLA-Sharing-1.0 asks that data shared onward stays under the same terms. The
private Kaggle Dataset and any published shards must carry this license. The valid file begins
mid-story, so its first "story" is a fragment; it goes through the same filters as any other.

---

## ADR-008: tokenizers pinned below 1.0 (2026-12-24, Phase 2)

**Context.** tokenizers v1 removes `pre_tokenizers.ByteLevel` (it becomes `BPE(byte_level=True)` +
`Split` + piece normalizers) and rewrites legacy `tokenizer.json` files on load. The roadmap's
llama.cpp compatibility (the GPT-2 pre-tokenizer mapping) is built on the 0.x `ByteLevel` layout.
Kaggle and the local venv both have 0.23.3.

**Decision.** `pyproject.toml` requires `tokenizers>=0.21,<1.0`. The Kaggle notebook asserts the
major version is 0, because `--no-deps` doesn't enforce the pin.

**Consequences.** Moving to v1 needs its own ADR and a re-run of the Phase 9 tokenizer-parity gate.

---

## ADR-009: Independent hash windows for split, tokenizer sample and dev sample (2026-12-24, Phase 2)

**Context.** The split uses `int(key[:8], 16) % 10000`. Reusing those bits for the 25% tokenizer
sample or the `--sample-frac` dev subsample would correlate them with the split. For example, a 1%
dev sample on `key[:8]` would contain only val/test stories.

**Decision.** `key[0:8]` drives the split, `key[8:16]` the tokenizer sample (train stories only),
and `key[16:24]` the dev subsample. `tests/test_split.py` checks that the samples are unbiased with
respect to the split.

**Consequences.** The tokenizer sample is a function of the story alone, so it is input-order
independent.

---

## ADR-010: Contamination coverage counts unique n-grams (2026-12-24, Phase 2)

**Context.** The roadmap defines coverage as the fraction of an eval story's 13-grams present in
train, but doesn't say how repeats are counted or what "strip punctuation" means.

**Decision.**
- ASCII punctuation is **deleted**, not replaced by a space, so `don't` becomes `dont`.
- Coverage = |unique eval n-gram hashes found in train| / |unique eval n-gram hashes|, so a repeated
  phrase is never double counted.
- A story with fewer than 13 words is one gram of all its words, as the roadmap specifies. A story
  with no words has coverage 0.

**Consequences.** Coverage stays in [0, 1], and a repeated phrase counts once.

---

## ADR-011: Splits ordered by story key; train shuffled from that order (2026-12-24, Phase 2)

**Context.** The shards must be byte-identical across runs and must not depend on input order.

**Decision.** Each split is sorted by story key. val and test keep that order; train is permuted
with `np.random.default_rng(shuffle_seed).permutation`. Dedup keeps the first occurrence (train file
before valid file). `meta.json` holds no timestamps or absolute paths.

**Consequences.** Re-running gives identical bytes (tested on a synthetic corpus, and on the 1% real
sample run twice). Only dedup's "first occurrence" depends on file order, and only when two stories
differ by case or whitespace.

---

## ADR-012: Kaggle Dataset mount path (2026-12-24, Phase 2)

**Context.** Phase 1 assumed `/kaggle/input/edgelm-tinystories-v1`. Kaggle mounts a private dataset
under the owner's handle, and a dataset made from notebook output keeps the notebook's `out/` folder.

**Decision.** The private Dataset `edgelm-tinystories-v1` (owner `shivsunder06`) mounts at
`/kaggle/input/datasets/shivsunder06/edgelm-tinystories-v1/out/` (user-confirmed: `train.bin` is
there). `data.data_dir` in `configs/edgelm_100m.yaml` and `configs/pilot_10m.yaml` points there.

**Consequences.** `data.data_dir` is excluded from `config_hash`, so the change doesn't alter run
identity. If the dataset is re-published or renamed, only this path changes. Phase 4's loader should
check that `meta.json` in that directory matches the SHA-256s in `benchmarks/results/phase2_full_meta.json`.

---

## ADR-013: transformers pinned for the HF parity tests (2026-12-24, Phase 3)

**Context.** The roadmap says to pin `transformers` in `[dev]` once the parity tests pass, because
the Llama RoPE config API drifts between versions. transformers 5.x takes RoPE settings as
`rope_parameters={"rope_type": "default", "rope_theta": ...}`, and older versions take `rope_theta`.
transformers >= 5.21 requires Python 3.11.

**Decision.**
- `[dev]` pins `transformers==5.27.1` on Python >= 3.11, the version all Phase 3 parity tests passed
  with (Linux, torch 2.16.0 CPU; `benchmarks/results/phase3_hf_parity.json`).
- Python 3.10 gets `transformers>=5.20,<5.21`.
- `edgelm.export.hf_config.to_llama_config` checks the installed `LlamaConfig` signature and supports
  both RoPE layouts. The legacy path is tested with a stand-in class.
- `[export]` stays unpinned until Phase 9 settles the export environment.

**Consequences.** Bumping transformers requires re-running `tests/test_hf_parity.py`, including
`-m slow`.

---

## ADR-014: Phase 3 model implementation notes (2026-12-24, Phase 3)

- **RoPE cos/sin dtype:** follows the hidden-state dtype, as in HF. Under FP16 autocast the
  residual stream is FP32, so cos/sin and the rotation stay FP32.
- **Tying:** `lm_head.weight` *is* `model.embed_tokens.weight` (one Parameter). The state dict holds
  both keys, so it loads into HF `LlamaForCausalLM` with `strict=True` in both directions.
  safetensors files drop `lm_head.weight` and re-tie on load.
- **Parameter counting** dedupes by Parameter identity, not `data_ptr`, so it works on the meta
  device (`scripts/print_model_summary.py` builds models there).
- **`generate()`** returns prompt + generated ids, including the EOS when one is produced (the
  same as HF `generate`).
- **Local torch:** torch can't load on the Windows dev machine (Application Control policy). Torch
  tests run in CI and in a local `python:3.11` Docker container with CPU torch.

## ADR-015: Phase 4 training-engine design notes (2026-12-24, Phase 4)

- **Data stream.** Chunks of `seq_len + 1` tokens are cut from the whole shard, so they cross
  document boundaries and long documents (p99 559 tokens > 512 context) are split, never truncated.
  Each epoch's permutation is truncated to whole `world × micro` blocks; the dropped remainder (fewer
  than one block) is a different set of chunks each epoch. The cursor is global and identical on
  every rank, so rank 0 saves it.
- **Checkpoints.**
  - `step_<N>` (unpadded). `COMPLETE` is written last and lists the SHA-256 of every other file;
    `verify_checkpoint.py` re-checks them.
  - Each checkpoint carries a copy of `metrics.jsonl`, so a Hub download brings the metrics with it.
  - Re-saving an existing complete step is a no-op.
- **Best checkpoint.** Every checkpoint runs an eval first (if none ran at that step), so every
  checkpoint has a val loss. The best one is protected from local pruning, so up to
  `keep_local_ckpts + 1` stay on disk. On the Hub its weights, config and meta are also copied to
  `ckpt/best/`, which pruning never touches.
- **Resume guards.** These are hard errors unless `--allow-config-change` is given; with the flag
  the change is logged in the `start` event:
  - a config-hash change
  - a world-size change (it changes `tokens_per_step`, and with it the LR schedule)
  - a change in the data `meta.json` SHA-256

  `--resume none` refuses a checkpoint dir that already holds checkpoints. A Hub error other than
  "repo or folder not found" propagates, so a network failure can never silently turn a resume
  into a fresh start.
- **Rank agreement.** Rank 0 makes these decisions and broadcasts them:
  - the stop decision, every step
  - the resume path, including any error, so other ranks don't hang
  - whether a checkpoint already exists

  Log, eval and checkpoint run on fixed step multiples, so all ranks issue the same collectives.
- **Metrics.** `metrics.jsonl` is the source of truth. On resume, records after the resumed step are
  dropped, because those steps are re-run. W&B resumes with `id` and `resume="allow"`; it may drop
  re-logged steps, which is harmless because the JSONL is complete. Without `WANDB_API_KEY`, W&B
  runs offline instead of prompting, so a missing secret can't hang a Kaggle job.
- **Precision.** `amp_dtype: fp16` on a CPU device falls back to FP32 with a warning, because
  autocast FP16 and GradScaler need CUDA. All CPU tests run in FP32.
- **Metric definitions.**
  - MFU = `tok/s × (6N + 12·L·d·T) / (world × 65e12)`, where 65 TFLOPS is the T4 dense FP16 peak.
  - `tok_per_s` and `step_time_s` cover training steps only (eval and checkpoint time excluded).
  - `max_mem_gb` is `torch.cuda.max_memory_allocated / 1e9`, and 0 on CPU.
- **Session timer.** `max_session_hours` counts from the `Trainer`'s construction, not from the
  start of the Kaggle session, so leave headroom for setup cells. SIGTERM/SIGINT set a flag, and
  the run stops at the next step boundary. Under an external kill this is best effort, because
  torchrun may SIGKILL workers after its own grace period; the time limit is the main mechanism.
- **CLI additions beyond the roadmap interface.** `--stop-after-steps N` (graceful stop after N steps
  this session, for the Phase 5 kill/resume check) and `--device {cuda,cpu}`.
- **DDP buffers.** The RoPE tables are identical constants, so the per-forward buffer broadcast is
  turned off. torch 2.16 renamed `broadcast_buffers` to `forward_sync_buffers`, and Kaggle's torch
  2.11 is older, so the kwarg is feature-detected.
- **Tests.** Multi-process tests use `torch.multiprocessing.spawn` with a `file://` rendezvous, and
  each run gets a new process group. They are skipped on Windows (no torch locally); they run in CI
  and in the `edgelm-dev` container. The tests were mutation-checked: each of these mutations makes
  the resume or DDP tests fail.
  - skipping the optimizer restore
  - saving the data cursor one block early
  - removing the DDP wrapper
  - applying `no_sync` to every micro-step

## ADR-016: Phase 5 pilot harness (2026-12-24, Phase 5)

- **One process per sweep point.** `benchmarks/throughput_sweep.py` runs as a driver that
  launches a fresh `torchrun` per `(world, micro_bs, compile)` point.
  - A CUDA OOM on only one rank would leave the other rank blocked in an NCCL all-reduce. With
    one process per point, torchrun tears the group down and the point is recorded as `oom`,
    `error` or `timeout`.
  - Each point also gets clean memory counters and a fresh compile cache.
  - Results are merged into the JSON after every point, so a dead session keeps what it measured.
  - The worker runs the trainer's own step code (`run_micro_steps`, unscale, clip, scaler
    step/update), so the sweep measures the real step.
- **Sweep length on Kaggle.** The notebook runs 5 warmup + 10 timed steps per point; the
  script default is the roadmap's 10 + 20. Each step trains 262,144 tokens, so 16 points at
  10 + 20 steps would use most of the 3 GPU-h by themselves [ESTIMATE: 1.5 h at ~58k tok/s for
  2 GPUs, from 30% MFU]. 10 timed multi-second steps give a stable mean.
- **Choice rule.** Use the fastest `ok` world-2 point with finite losses and peak reserved
  memory ≤ 13.5 GB (≥ 1.5 GB headroom on a T4). The 100M smoke test runs on that point.
- **Automated kill test.** `benchmarks/kill_resume.py` SIGKILLs the whole process tree at step
  1,100, the way a session dies, with no graceful save.
  - torchrun starts its workers with `start_new_session=True`, so killing torchrun's process
    group alone would leave orphan workers holding the GPUs. The script collects all descendants
    from `/proc` and kills those too.
  - Because it is automatic, the notebook also works as an unattended commit run.
  - The newest complete checkpoint's `meta.json` is saved into `kill_report.json`, because later
    pruning deletes that checkpoint.
- **Pilot `log_every: 1`.** This logs the step-0 loss (P5-AC2) and the first post-resume loss
  (P5-AC3). `log.*` is excluded from `config_hash`.
- **Logging-only additions to the Phase 4 trainer** (no change to training logic):
  - the start event records `wandb_run_id` and the restored `data_state`
  - checkpoint `meta.json` records `data_state` and `wandb_run_id`
  - the checkpoint event records `ckpt_save_s`
  - `HubSync.upload_seconds` and a final `hub` event record the upload times
- **`verify_shards.py --report`.** Kaggle mounts input datasets read-only, so the default
  report write into the data dir now falls back to printing.
- **Repos and code pin.** The notebook gets the HF username from `whoami()` and uses
  `<user>/edgelm-pilot-ckpt` and `<user>/edgelm-smoke-ckpt`. It clones the git tag `pilot-v1`.
- **Rehearsal.** A CPU rehearsal on the 1% data sample ran the whole path. The kill at step 30
  resumed from `step_20`, and the replayed steps matched exactly; LR, run id and cursor checks
  passed. At step 20 the loss falls steeply, so the "first loss within ±0.05 of the pre-kill
  EMA" check failed there (Δ 0.61). The real kill is at step 1,100, where the curve is expected
  to be flatter [ESTIMATE], and the replayed-step loss differences are reported alongside.

---

## ADR-017: Phase 5 results set the 100M batch layout and turn compile on (2026-12-24, Phase 5)

**Context.** Pilot attempt 2 (`notebooks/kaggle/01_pilot.ipynb`, tag `pilot-v1`) ran top to
bottom on Kaggle 2× T4. All 16 sweep points are in `benchmarks/results/throughput_t4x2.json`.
Every other output is in `benchmarks/results/phase5_pilot/`, and `experiments/scaling/pilot_report.md`
summarizes them.

**Decision.** `configs/edgelm_100m.yaml` uses `micro_batch_size: 16`, `grad_accum_steps: 16` and
`compile: true`. This is the sweep's chosen point, `world=2|micro_bs=16|compile=on`:
- 45,280 tok/s, 6.49 GB peak reserved and MFU 23.5%.
- Eager mode at the same micro_bs ran at 29,846 tok/s and reserved 9.03 GB.
- With compile, micro_bs 32 was 2% slower (44,396 tok/s) and reserved 10.41 GB.
- The 100M smoke test ran 100 steps on this point with finite, decreasing loss, at 43,998 tok/s
  by step 100. It saved a checkpoint in 5.04 s and uploaded it to the Hub in 12.9 s.
- `torch.compile` stays an optional flag whose dataclass default is off (CLAUDE.md). This
  config turns it on because the roadmap's Phase 5 step 8 has the measurements decide.

**Consequences.**
- The `config_hash` of the 100M config changes. No 100M run exists yet, so nothing has to
  resume across the change.
- The trainer compiles after it loads a checkpoint, and it saves and evaluates from the
  unwrapped model, so checkpoints do not depend on compile. Every session start pays one
  compile (the first 10 smoke steps ran at 30,511 tok/s).
- Fallback: if compile fails in Phase 6 or 7, set `train.compile: false` and resume with
  `--allow-config-change`. Eager micro_bs 16 runs at 29,846 tok/s with 9.03 GB reserved.
- ADR-012's dataset path held in attempt 2, so attempt 1 most likely failed because the dataset was not
  attached.
- Phase 7 inputs from the pilot report:
  - The roadmap formula `min(4 epochs, 0.85 × tok/s × 16.5 h)` evaluates to the 4-epoch cap
    (2,141,791,360 tokens) at both the sweep and the smoke throughput.
  - That disagrees with CLAUDE.md's "2–3 epochs". Phase 7 decides.
  - Smoke throughput fell 3.9% over 100 steps. Watch it in the first full session.

---

## ADR-018: Phase 6 ablation harness and the pre-registered rules (2026-12-24, Phase 6)

Written before any Phase 6 run. Nothing here is a result.

**Runs.** `notebooks/kaggle/02_ablations.ipynb` runs six runs one after another, each in its own
`torchrun` process with its own run directory and W&B run:
- the proxies `gqa`, `mha` and `untied`, 150M tokens each;
- the 100M LR probes `lr3e-4`, `lr6e-4` and `lr1.2e-3`, 100 steps each.

The harness works like this:
- A failed run is recorded in `runs.json` (exit code, attempts, minutes), and the notebook moves
  on. P6-AC1 allows failures if they are documented.
- A proxy that runs out of memory is retried once from scratch with micro_bs 32 × grad_accum 4.
  That keeps 131,072 tokens per step and the same global data order. The micro_bs 64 layout
  is untested at L9 [ESTIMATE: about 10 GB per GPU, scaled from the pilot's 8.31 GB at L6].
- Checkpoints are deleted after each run; only `metrics.jsonl` is kept. Nothing is uploaded, so
  no HF token is needed.
- Following the roadmap's configs, the proxies run eager (`compile: false`). The LR probes copy
  `configs/edgelm_100m.yaml` as of Phase 5, so they use micro_bs 16, grad_accum 16 and compile on.
- All runs log every step (`log_every: 1`), so the stability checks see every step.

**Analysis.** `experiments/ablations/analyze.py` writes `benchmarks/results/ablations.json` and
renders `docs/ablation_report.md` from that file alone. A test checks that every number in the
report comes from the JSON.
- Final val loss is the mean of the last 3 val evals. For the proxies these are the evals at
  steps 1,050, 1,100 and 1,144, the last one from the final save.
- FLOPs per token count the lm_head once whether tied or not. The embedding lookup does no
  matmul, so tied and untied have the same FLOPs (roadmap). The Phase 5 sweep helper would count
  an untied head twice.
- The spike check uses an EMA with decay 0.98 (roadmap Phase 6 prompt). Phase 5's P5-AC2 used
  α = 0.1, which is a different check.

**Clarification of the instability rule, fixed now, before any run.** The roadmap marks a probe
unstable on a loss spike over 0.5 nats above the EMA, a loss scale below 1, or a max grad norm
above 10× its median. Applied over the whole run, the grad-norm test would flag healthy runs:
- Phase 5 pilot (stable, `benchmarks/results/phase5_pilot/pilot_metrics.jsonl`): over steps 1–100
  the max grad norm was 25.30, at step 22, against a median of 1.154 (21.9×). Over steps 31–100 the
  ratio was 2.0×.
- Phase 5 100M smoke test (stable, `smoke_metrics.jsonl`): grad norm 24.56 at step 10, then
  0.34–1.20 through step 100.

So all three signals are measured only over the steps after `warmup_steps` (31–100 for the
probes, 101–1,144 for the proxies). Non-finite grad norms, from steps GradScaler skipped, are left
out of the grad-norm ratio and counted on their own. The loss-scale test covers fp16 overflow. A
non-finite training loss after warmup counts as unstable. The thresholds themselves are the
roadmap's.

**Decisions the rules can produce.**
- MHA → `model.n_layers: 13`, `model.n_kv_heads: 12` (98,324,736 params).
- Untied → `model.tie_embeddings: false`.
- A new peak LR → `train.lr_peak`, with `train.lr_min` keeping the config's ratio of 0.1. The
  ratio is my choice; the roadmap doesn't specify `lr_min` for this case.
- A missing or incomplete run keeps that question's default and is reported as no evidence.
- The LR probe tests GQA L15. If the attention decision switches to MHA L13, the LR result
  carries over untested.

**Context length.** It is not ablated. The val p95 document length is 378 tokens (train 369;
`benchmarks/results/phase2_full_meta.json`), at most 512, so the roadmap rule keeps
`max_seq_len: 512`. The optional 256-vs-512 stretch run is not scheduled.

**Code pin.** The notebook clones the git tag `ablations-v1`.

## ADR-019: Phase 6 results keep GQA, tied embeddings and peak LR 6e-4 (2026-12-24, Phase 6)

Kaggle 2× T4 run of `notebooks/kaggle/02_ablations.ipynb` at tag `ablations-v1` (`31b16cf`). All
six runs finished on the first attempt, with no OOM retry (`benchmarks/results/phase6_ablations/runs.json`).
The numbers below come from `benchmarks/results/ablations.json`; the full tables are in
`docs/ablation_report.md`. The rules are the pre-registered ones in ADR-018. Every decision uses the
val split, and each config has one seed.

**Decision 1: attention stays GQA (L15, KV4).** The GQA proxy's final val loss was 1.4449 and the
MHA proxy's 1.4498. The MHA advantage is −0.0049 nats against a threshold of 0.0200, so there is
no detectable difference, and the rule keeps GQA. GQA also keeps the smaller KV cache on the
phone. The proxies' parameter counts differ by 0.004% and their FLOPs per token by 1.9%. Both
trained 149,946,368 tokens.

**Decision 2: embeddings stay tied.** The untied proxy reached 1.4537. The untied advantage is
−0.0088 nats against a threshold of 0.0300, so there is no detectable difference. Tied is also
6,291,456 parameters smaller in the full model. At proxy scale the embedding is 18.2% of the
parameters, but in the full model it is 6.2%.

**Decision 3: peak LR stays 6e-4.** All three 100M probes were stable after warmup by the ADR-018
rules (no spike above 0.5 nats over the EMA, minimum loss scale 65,536, no non-finite loss).
- **6e-4:** final val 3.2127 (mean of the last 3 val evals).
- **3e-4:** 3.3255.
- **1.2e-3:** 3.8310. It is worse than 6e-4, so the 1e-3 option is not taken.

The 1.2e-3 probe came closest to the grad-norm limit: max 5.1206 against a median of 0.5619
after warmup, about 9.1× against the 10× limit. During warmup, its train loss jumped back to
about 8.9 nats at step 10 (`experiments/ablations/plots/lr_probes_loss.png`). The rules exclude
warmup, and the decision would be the same either way.

**Context length stays 512.** It was not ablated (ADR-018): the val p95 document length is 378.

**Config.** `analyze.py` reports `config_changes: none`. `configs/edgelm_100m.yaml` already has
n_layers 15, n_kv_heads 4, tie_embeddings true, lr_peak 6.0e-4 and max_seq_len 512, so it is not
edited. P6-AC4 is met by these values together with this entry.

**Reproducibility.** `analyze.py`, re-run locally (Python 3.10) on the copied metrics, gave the
same decisions and the same JSON as the Kaggle run (Python 3.13). The only differences were in
the last digit of the float `mean_tok_per_s` and in the relative plot paths.

**Cost.** Kaggle reported a runtime of 1 h 45 m 28 s (1.758 h), and `session.json` 1.753 h. T4 ×2
is not billed per GPU (ADR-006), so this is within the 4.0 GPU-h Phase 6 budget.

## ADR-020: Phase 7 token budget, frozen config and the unattended session guard (2026-12-25, Phase 7)

Written before any Phase 7 run. The numbers here come from committed results; anything
projected is marked `[ESTIMATE]`.

**Token budget: 8,170 steps = 2,141,716,480 tokens = 3.9999 epochs.**
`scripts/compute_token_budget.py` applies the roadmap formula to the measured inputs:
- the Phase 5 sweep point that matches the config: world 2, micro_bs 16, grad_accum 16,
  compile on, 45,280 tok/s (`benchmarks/results/throughput_t4x2.json`);
- 535,447,840 train tokens (`benchmarks/results/phase2_full_meta.json`).

The result is min(4 × 535,447,840 = 2,141,791,360, ⌊0.85 × 45,280 × 16.5 h × 3600⌋ =
2,286,205,710), rounded down to whole steps of 262,144. **The 4-epoch cap binds.**

This differs from the roadmap's and CLAUDE.md's "2–3 epochs". That figure was an `[ESTIMATE]`
made before throughput was measured; the formula is the rule, and the measured rate is higher than
assumed. Repeated data is protected by the early-stop rule (val loss rising across an epoch
boundary → use the best-val checkpoint).

At the sweep rate the run trains for about 13.1 h `[ESTIMATE]`:
- Session A covers steps 0 → about 5,347, stopping at the 8.6 h cap.
- Session B covers the remaining ~2,823 steps in about 4.5 h.
- Including setup and checks, about 14 GPU-h `[ESTIMATE]`, within the 18 h budget.

The loader's epoch is 32,681 micro-steps (2,042.56 steps), so the epoch boundaries fall in steps
2,043, 4,086 and 6,128. The run ends at epoch 3.99988, without starting a fifth pass.

**Frozen config** (`configs/edgelm_100m.yaml`, config hash `59f8679b…`, recorded in
`docs/training_log.md`; tag `pretrain-v1`). This is the review prompt's audit:
- **Batch:** micro_bs 16 × grad_accum 16 × 2 × 512 = 262,144 tokens per step (ADR-017).
- **Model and LR:** GQA L15 KV4, tied embeddings, peak LR 6e-4 / min 6e-5, warmup 200 (ADR-019).
- **total_tokens:** 2,141,716,480, written by `compute_token_budget.py --write` as a one-line
  edit.
- **ckpt_every 200:** about 19.3 min at 45,280 tok/s `[ESTIMATE]`, within the 30 min rule. The
  Phase 5 smoke test measured a 5.04 s save and a 12.9 s upload of a 100M checkpoint
  (`experiments/scaling/pilot_report.md`), and the upload runs in the background.
- **max_session_hours 8.6:** counted from trainer start. That leaves about 3 h of the 12 h
  Kaggle cap for setup, the final upload and the checks.
- **eval_every 100, eval_batches 16:** 512 fixed val chunks per eval, 9.6% of the 5,308 val
  chunks.
- **log.log_every 10 → 1:** the stability and resume checks need every step. The `log` section
  is not in the config hash.

**The guard: `scripts/pretrain_guard.py` (not in the roadmap's file list).** Phase 7 runs as
Kaggle commit runs that nobody watches. The roadmap's "check W&B after 10 minutes" and "stop
immediately if a check fails" therefore need automation. The guard launches torchrun and polls
`metrics.jsonl`. It only looks at the session it launched (the `start` event stamped after its
launch). When a kill criterion is met, it SIGKILLs torchrun and its workers, so no checkpoint is
saved and nothing bad becomes the newest Hub checkpoint.

The kill criteria:
- **Resume continuity (P7-AC2):** the resume step matches the checkpoint; the first record is
  the next step; its LR equals `lr_at`; the W&B run id is unchanged; and the restored
  `{epoch, cursor}` equals the one the data order implies for that step. The expected state is
  computed independently, mirroring `PackedDataStream`, and tested against it.
- **Resume loss:** within ±0.05 of the pre-stop EMA. This uses alpha 0.1, the same as P5-AC3.
- **Fresh start:** the step-0 loss is within ±0.3 of ln(8192).
- **Loss scale below 1, or 3 non-finite losses in a row** ("persistent NaN").
- **An unrecovered spike.** A spike is a loss more than 0.5 nats above an EMA with decay 0.98,
  seeded after warmup (as ADR-018). It is unrecovered if the mean loss over steps s+91..s+100 is
  still more than 0.5 above the pre-spike EMA.

Warn only:
- **Throughput** more than 10% below the previous session's median (steps 21–60 of the
  session), or below the sweep rate for session A.
- **Val loss rising across an epoch boundary.** The eval at epoch_float == k counts as the end
  of epoch k, since the loader wraps lazily. The early-stop rule is applied at the review between
  sessions, and the best-val checkpoint is always kept (locally protected, and on the Hub as
  `ckpt/best/`).

**Rollback procedure.** A rollback after an unrecovered spike (resume from an earlier step with
lr_peak × 0.7) is set in notebook cell 1. The notebook first deletes the remote checkpoints newer
than the rollback step. Otherwise HubSync's keep-newest-2 pruning, which orders by step number,
would delete the new run's checkpoints.

**Session labels.** Session `A` must start fresh, and every later letter must resume. This
stops a mistyped repo or a stale Hub repo from silently turning a resume into a fresh start, or
the other way round.

**Full-val loss: `scripts/eval_val_loss.py` (not in the roadmap's file list).** Roadmap step 8
asks for the val loss on the full val set. The script uses the trainer's packed-chunk protocol
over all 5,308 val chunks (batch 4, so none are dropped). It is not Phase 8's per-document
perplexity, which stays in Phase 8.

**Summary.** `scripts/summarize_pretrain.py` writes `pretrain_summary.json` from `metrics.jsonl`,
using the GPU-h and incidents from the session table in `docs/training_log.md`. On Kaggle the
GPU-h is unknown, so the committed summary is regenerated locally once the quota readings are
in.

**Rehearsal (CPU, `edgelm-dev`, real trainer via torchrun/gloo, tiny model on `data/dev01_a`).**
- Session A ran with `--stop-after-steps 30`; session B resumed. The guard passed all six resume
  checks, including restored data state {epoch 0, cursor 240} = expected.
- A resume with an LR the guard did not expect was killed on the first record (exit 3, 3
  processes killed, no new checkpoint).
- The rehearsal found one bug, now fixed with a regression test. A 120 s clock slack let the
  guard take the previous session's start event as its own, which skipped the resume checks
  when sessions were less than 2 min apart.

## ADR-021: Phase 8 evaluation protocols, the test-once rule and the prompt set (2026-12-26, Phase 8)

**Context.** Phase 8 measures the final checkpoint (`step_8170`, ADR-020) on the held-out test
split, which may be evaluated once. The roadmap also asks for two identical runs (P8-AC1), a
scaling study over the pilot, a proxy and the 100M model, and 60 tagged generations.

**Doc protocol (primary), FP32.** Each story `[BOS] story [EOS]` is scored on its own with a
sliding window (context 512, stride 256), so every token after BOS is a target exactly once and
each later target has at least 257 tokens of context. Scoring runs in FP32 by default (`--amp`),
so the reported numbers carry no FP16 rounding; the trainer's evals used FP16. Story bytes for
BPB are the sum of each token's byte length (each character of a byte-level BPE vocab string is
one byte). That is exact for this tokenizer, and a test checks it against UTF-8 lengths of the
decoded stories.

**llama.cpp protocol (secondary).** `llamacpp_protocol_ppl` mirrors `perplexity()` in
`third_party/llama.cpp/tools/perplexity/perplexity.cpp` at b13683 (lines 442-654, cited in the
docstring). Those lines were read: the file is tokenized once with special tokens (one BOS); there
are `n_tokens / n_ctx` chunks; the first token of each chunk is replaced by BOS when the vocab's
`add_bos` is set; positions `n_ctx/2 .. n_ctx-2` score the next token, so each chunk contributes
`n_ctx/2 - 1` targets. The mirror assumes `add_bos = true`, because the tokenizer's
`tokenizer_config.json` has `add_bos_token: true`. Phase 9 confirms this against the GGUF
metadata.

**Test once, logged.** `scripts/evaluate.py --split test` writes a `started` entry to
`benchmarks/results/test_access_log.json` (with the checkpoint's sha256) before it reads the test
split. It marks the entry `completed` (with the test metrics) or `failed`. It refuses a second
test evaluation of the same checkpoint unless `--force-retest` is given, which is logged as
`forced`.

**Determinism (P8-AC1) without a second test evaluation.** The notebook runs the full test run
once, then reruns everything that does not touch test (val doc protocol, the 200 generations,
prompt checks) and compares the shared sections. Only timestamps, wall-clock seconds, the
checkpoint path and the keys that differ by design between a test run and a val run are ignored;
the report lists them. Efficiency timings are measurements, so they are not compared. On CPU the
tests show that two full test runs (the second forced) are identical apart from those keys.

**Prompts (`scripts/make_story_prompts.py`).**
- 25 handwritten openings, plus the first sentences of the first 25 suitable val stories, taken
  in key order.
- The val/test split is recomputed locally from the raw files with the Phase 2 rules. It
  reproduces the Phase 2 counts exactly (13,722 val and 13,537 test stories).
- No prompt occurs in any test story: lowercased, whitespace-collapsed substring check. 14 val
  first sentences were skipped for occurring in a test story.
- Every chosen val story's 13-gram coverage is below the contamination threshold (maximum 0.25),
  so it is in `val.bin`.
- On Kaggle, `evaluate.py` re-checks against the real shards: every val prompt must start a val
  story, and in the test run no prompt may occur in a test story.

**Generations.** Each sampled generation is seeded by `seed * 1_000_000 + prompt index`, so it
does not depend on run order. The metrics are corpus-level distinct-1/2/3, mean rep-4, EOS rate
and length. The reference is 150 val stories, evenly spaced over the val split; compare it with
`sampled_all` (150 texts), because distinct-n falls as a set grows.

**60 tagged samples.** The roadmap asks for "60 sampled generations (seed 0)", but there are only
50 prompts. So the sample is seed 0 for all 50 prompts plus seed 1 for prompts 1-10. Claude (the
coding agent) assigns the tags by reading each sample; the report says so, and the user can
spot-check them. `render_eval_reports.py` rejects unknown tags and requires `no_eos_abrupt_end`
whenever generation hit the token limit.

**Scaling: two points, not three.** The Phase 6 17.3M proxy checkpoints were deleted after each
ablation run to free disk (`02_ablations.ipynb` cell 5 kept only `metrics.jsonl`), and Phase 8
does not retrain. `scaling.json` therefore has the pilot (12.6M, its own logged test evaluation)
and the 100M model (reused from the access log), labelled "different token budgets: confounded",
with a note on the missing proxy.

**Baseline.** `roneneldan/TinyStories-33M` BPB with its own tokenizer, on the same test stories
and with the same `[bos] text [eos]` accounting. It is optional (a failure is recorded, and the
run continues) and labelled as possibly having seen the stories in training.

**Reports.** `scripts/render_eval_reports.py` renders `docs/evaluation_report.md`,
`docs/error_analysis.md` and `experiments/scaling/scaling_report.md` from the result JSON. It
refuses to write a placeholder.

## ADR-022: Product pivot to Tug of Words, and a Phase 8b feasibility gate (2026-12-26, after Phase 8)

**Status: accepted by the owner (2026-12-26), as drafted, including the Phase 8b thresholds.**
Nothing in Phases 1–8 changes. Clue sentences for Phase 8b are AI-drafted (Claude) before any
model scoring, and the frame file records that.

**Context.** Phase 8 closed with the base model `step_8170` measured on test (ADR-021,
`benchmarks/results/eval_100m.json`). The planned app, story continuation, works but is a weak
product. A product discussion (2026-12-26) compared about 25 concepts: party games, graded
readers, writing aids and prediction-based games. The strongest fit for a 100M TinyStories model
is a game built on **next-word prediction** rather than on long generation:
- Next-word prediction is what the model is trained for. Long generation is its weak point: in
  the error analysis 26 of 60 sampled stories had at least one tagged error
  (`docs/error_analysis.md`).
- Scoring is one forward pass per turn, deterministic, and cheap on a phone.
- Odd generations are never shown to players.
- The original deliverable (a story screen) can stay as a secondary mode.

**Decision.**
1. **Product: Tug of Words.** Two teams share one phone. A round has a frame sentence that ends
   just before a word (for example "Mia slowly opened the ___") and two target words (box vs
   door). Teams take turns adding a clue sentence before the frame, without using either target.
   After each turn the app shows the model's probability for each target; the team ahead after
   the last turn wins. The game engine (rules, turns, scores, clue validation) is deterministic
   Kotlin; the model only scores.
2. **No re-pretraining, no tokenizer or architecture change.** `step_8170` is the model.
3. **Phase 8b, a feasibility gate, comes before Phase 9.** It measures whether clue sentences
   steer the base model reliably, and whether the neural model beats an n-gram baseline, before
   any app work. Fine-tuning is **not** planned: it is considered only if 8b shows steering is
   too weak, and then needs a new ADR.
4. **Fallback.** If 8b fails, Phase 9–11 proceed as originally written (story app). The pivot
   cannot cost the original deliverable.
5. **Phase 9 gains P9-AC9** (quantization must not change which word wins). **Phase 10** keeps
   P10-AC1..7 for the story screen and adds the game screen; its game criteria are written at the
   start of Phase 10, from the 8b results. **Phase 11** presents the game as the headline.

**Why a gate, and why the n-gram baseline.** The game only works if clues move the prediction
enough to be fun, but not so much that the last clue always wins. That is unknown for this model
and is cheap to measure. The n-gram baseline answers the portfolio question: if word counts steer
as well as the transformer, the neural model adds little. The transformer should win when the
deciding clue is several sentences before the frame, and 8b tests that directly.

**Data hygiene.** 8b uses no test data. Frames, clues and the n-gram baseline use the train split
or handwritten text; any check against real stories uses val.

**Compute.** 0 GPU-h: about 100 triples × 15 contexts of under 200 tokens is a few thousand
forward passes, which runs on CPU in `edgelm-dev` in minutes `[ESTIMATE]`.

**Consequences.**
- CLAUDE.md's "The UI is story continuation, not chat" becomes "story continuation and the Tug
  of Words game, never chat".
- The weekly GPU plan is unchanged (8b and 9 use no GPU).
- Thresholds: as drafted in the roadmap's Phase 8b. Clue author: Claude (AI-drafted).

### ADR-022 addendum: Phase 8b run 2 (2026-12-26, written before run 2 is scored)

**Run 1** (code `dffa77f`, `frames.jsonl`, 101 triples; bundle in `benchmarks/results/phase8b_run1/`) failed P8b-AC1: 30 balanced triples, threshold 60. AC2 passed (move 92.2%, win 92.2%), AC3 passed (last clue wins 51.7%) and AC4 passed (far win 88.3% vs n-gram 50.0%). Under the rule "AC1 or AC3 fail only → adjust the frame set or the rules, at most once, then re-run", the owner chose to adjust the frame set.

**A caveat on AC4.** The frames are 3–4 tokens long, so the 5-gram's 4-token context never reaches a clue. Each triple gets exactly two n-gram scores, and the n-gram's win rate is 50% by construction. AC4 stays as pre-registered, but it shows only that the clues matter, not that the transformer beats a baseline that can see them.

**Run 2 frame set.** `benchmarks/steering/frames_v2.jsonl`: 150 new triples, `r2_001`–`r2_150`, AI-drafted by Claude. It reuses no run-1 pair, and every target is a single token. Pairs were chosen with continuation counts from a 1% train sample (dev only; no val or test), aiming for frames whose two continuations are near even. Provenance and sha256 are in `frames_v2_meta.json`. All 150 are scored and none is dropped after scoring. P8b-AC1 = the number of balanced triples among the 150, threshold ≥ 60 unchanged; the yield is reported. AC2–AC4 are measured on the balanced triples, with thresholds unchanged. This is the one permitted adjustment. If run 2 fails any AC, Phase 8b fails and Phases 9–11 follow the original plan.

**Supplementary clue-aware baseline (not an AC).** This is `src/edgelm/evaluation/assoc.py`. It adds an evidence term to the 5-gram log-odds: Σ over the distinct non-special context tokens w of log((D(w,a)+1)/(D(a)+2)) − log((D(w,b)+1)/(D(b)+2)), where D counts train stories. It is reported on the transformer's balanced triples, next to the AC4 numbers, and decides nothing. It is reported whether it scores higher or lower than the transformer.

### ADR-022 result: Phase 8b failed (2026-12-26)

Run 2 (code `ad75c0c`, `frames_v2.jsonl` sha `9067ac61…`, 150 triples, CPU 0.39 h, determinism identical; bundle in `benchmarks/results/phase8b_run2/`) failed P8b-AC1: 57 balanced triples, threshold 60. AC2 passed (move 88.9%, win 86.3%), AC3 passed (last clue wins 48.8%) and AC4 passed (far win 81.9% vs n-gram 50.0%, advantage 31.9 points). Run 2 was the one permitted adjustment, so **Phase 8b fails as pre-registered**. The threshold is not moved after the fact.

The supplementary clue-aware baseline (story co-occurrence, not an AC) won 74.9% of the filler contexts on the same triples, against 81.9% for the transformer. Most of the measured steering is word association that the 5-gram baseline could not see.

## ADR-023: Tug of Words after the failed gate: curated frames, relative scoring and a word-order check (2026-12-26, after Phase 8b)

**Status: accepted by the owner as drafted by Claude (2026-12-26).** This is written after seeing the Phase 8b results, so changes 1 and 2 are post hoc and are labelled that way wherever they are reported. ADR-022 and its failed result stand unchanged.

**Context.** Phase 8b failed only on AC1, which counts how many drafted frames start out balanced. The gameplay criteria (AC2–AC4) passed in both runs. But the clue-aware baseline shows that word co-occurrence explains most of the steering: 74.9% vs 81.9% on the filler contexts.

**Decision.**

1. **Curated frame pool (post hoc).** The game plays only frames already measured as balanced (|s0| ≤ ln 4) with `step_8170` in FP32. That gives 87 triples: 30 from run 1 and 57 from run 2, with no duplicate ids. The pool is fixed in `benchmarks/steering/game_pool.jsonl` with its sha256, and is built from the two run JSONs by a script, not by hand. No other frames are added before Phase 10. AC1's question ("do most drafted frames come out balanced?") is answered "no" and is reported. The game no longer depends on it.
2. **Relative scoring (post hoc).** A round's score is the change from its no-clue score, s − s0, so every round starts at 0. This metric is recomputed from the stored per-context scores in the run-1 and run-2 JSONs (0 GPU-h, no rerun) for the 87-triple pool: move rate, win rate, far-win rate and last-clue rate, beside the transformer and both baselines. It is reported as post hoc. The P9-AC9 quantization check uses the same relative score.
3. **Word-order check (pre-registered here, before any data exists).** Co-occurrence ignores word order, so contexts built as minimal pairs separate it from the transformer.
   - **Pairs.** Each item is a frame from the pool plus two clue sentences that use the same words in a different order or with a negation, so that one supports a and the other supports b. For example, "Mia wanted the cake, not the soup." and "Mia wanted the soup, not the cake."
   - **Set.** 40 items (80 contexts), AI-drafted by Claude in `benchmarks/steering/order_pairs.jsonl` and hashed before any scoring. Pair words must not leak into the target words (the existing `leaks` rule). Both sentences of an item must tokenize to the same multiset of tokens, which a test checks.
   - **Baseline by construction.** The co-occurrence term and the 5-gram score both sentences of an item the same, so the clue-aware baseline wins exactly one context per item (50%), or neither on a tie.
   - **P8c-AC1.** The transformer's relative score picks the intended word in at least 70% of the 80 contexts: at least 20 points over the 50% baseline.
   - **P8c-AC2.** In at least 50% of the 40 items, the transformer gets both contexts right.
   - **One run, no adjustment.** Run on Kaggle CPU with the same notebook pattern (about 0.4 h [ESTIMATE]).
   - **If it passes:** the README may claim that the model reads word order and negation, not only word association.
   - **If it fails:** the game still ships (changes 1–2), and the README states plainly that the steering is mostly word association (74.9% vs 81.9%).

**Consequences.**
- **Phase 9:** P9-AC9 applies to the 87-triple pool with relative scoring.
- **Phase 10:** the game screen plays only frames from `game_pool.jsonl`.
- **Phase 11:** the README reports, in this order, the 8b gate failure, the post-hoc fixes and the P8c result, and never presents the game as having passed 8b.
- **Cost:** 0 GPU-h; one CPU session [ESTIMATE].

### ADR-023 result: the word-order check failed (2026-12-26)

The one pre-registered run (code `298fc8f`, `order_pairs.jsonl` sha `e8dcc68f…`, CPU 0.17 h, determinism identical; bundle in `benchmarks/results/order_check/`) failed both criteria. P8c-AC1: the transformer scored 65.0% of the 80 contexts right (threshold 70%). P8c-AC2: it got both contexts right in 32.5% of the 40 items (threshold 50%). The 5-gram and the clue-aware baseline gave identical scores to the two clues of every item (difference 0.0), as designed; their context rates were 26.2% and 50.0%.

By template, the transformer scored "liked X more than Y" 91.7% (6 items), "did not like Y. … liked X." 75.0% (6), "wanted X, not Y" 63.6% (11) and "thought about X, not Y" 52.9% (17).

Exploratory, read after the result and not a criterion: in 34 of 40 items the clue meant to favour a scored higher than its swapped twin. But in 26 of 40 items both clues moved the score the same way, so the shared words outweigh order and in-sentence negation.

**Consequences, as written in ADR-023.** The game still ships with changes 1–2: the 87-triple pool and relative scoring. The README states plainly that the steering is mostly word association: the clue-aware baseline scored 74.9% vs the transformer's 81.9% on far contexts. It must not claim that the model reads word order or negation. The template breakdown may be reported as an exploratory design note, for example that in-sentence "not X" clues do not work.

## ADR-024: Phase 9 tooling: llama.cpp in Docker, an all-position logit dump, and the pre-tokenizer wrapper (2026-12-26, Phase 9)

**Status: accepted.** The owner chose the Docker build; the rest records how Part A was carried out.

**Context.** The roadmap builds llama.cpp natively on Windows. This machine has no CMake or C++ compiler, and Application Control already blocks local torch, so locally built binaries might be blocked as well. The `edgelm-dev` container (Linux, gcc 14.2, 16 cores) can build the pinned tag.

**Decisions.**

1. **Build in `edgelm-dev`.** `scripts/build_llamacpp.sh` replaces `build_llamacpp.ps1`, and `scripts/quantize_all.sh` replaces `quantize_all.ps1`. The build is Release, CPU, `GGML_NATIVE=ON`, OpenSSL, tests and server off, and goes to `build/llamacpp/` (gitignored), outside the submodule, which stays untouched. `llama-cli` is not built because it needs the disabled server; generation uses `llama-completion`. Every tool reports build 13683, commit `d5805a310`.
2. **Converter venv.** `/opt/llamaconv` inside the container holds the pinned `requirements-convert_hf_to_gguf.txt` (torch 2.11.0+cpu, transformers 4.57.6) and `gguf-py` from the submodule, separate from the project's environment.
3. **Pre-tokenizer wrapper.** At b13683 the hash table is `TextModel.get_vocab_base_pre` in `conversion/base.py`. `scripts/convert_with_edgelm_pretok.py` wraps that module's `sha256` name to record the hash the converter itself computes. It maps only `EDGELM_PRETOK_HASH` to `"gpt-2"` and re-raises any other unknown hash. The hash is pinned from the real tokenizer (sha `71c981…`) once it is available; the dev tokenizer's hash (`4861d13f…`) is passed with `--pretok-hash` only for Part A.
4. **All-position logit dump.** `llama-debug --save-logits` at this tag saves only the last position of a text prompt. P9-AC4 therefore uses `tools/edgelm_logits/edgelm_logits.cpp`, a small driver that links the same `libllama.so`, feeds exact token ids with logits requested at every position, and writes float32 logits. It has no kernels of its own. It replaces both `llama-debug` and the `llama-cpp-python` fallback, so there is no version skew.
5. **Pin check.** `llama-quantize` has no `--version` at this tag, so `check_llamacpp_pin.py` reads the banner it prints when it starts a job (given an empty input).
6. **Desktop CPU benchmark (step 9).** It runs in the container, which is Docker on WSL2, not native Windows. `cpu_bench.json` records that, and the README must say so.

**Part A result** (`benchmarks/results/phase9_part_a.json`, random-init tiny and 100M, dev tokenizer): HF parity max |Δ| 0.0, GGUF metadata all pass, 6/6 stress strings identical, F16 logit parity within the AC4 thresholds (100M: top-1 100%, mean KL 1.7e-8, max |Δ| 9.9e-4), quantization to Q8_0 and Q4_K_M with no fallback, pin check ok. Random weights check the pipeline only; Part B measures quality on `step_8170`.

## ADR-025: Phase 9 result, and Q8_0 as the app's single model file (2026-12-26, Phase 9)

**Status: accepted by the owner (2026-12-26).**

**Result.** Phase 9 Part B ran on `step_8170` (sha `017d1955…`) in `edgelm-dev` (ADR-024). P9-AC1 to AC8 pass; **P9-AC9 fails for Q4_K_M**. Results are in `benchmarks/results/{export_parity,quant_files,quant_quality,cpu_bench}.json` and rendered in `experiments/quantization/report.md`.

- P9-AC5: GGUF-F16 test.txt PPL 3.6773 vs PyTorch llama.cpp protocol 3.6772 (Phase 8), 5,218 chunks each.
- P9-AC6: Q8_0 107.3 MB, PPL 3.6801 (+0.0028), mean KLD 0.000171, same top token 99.40%, greedy output matches F16 for 101.8 tokens on average. Q4_K_M 61.8 MB, PPL 3.7157 (+0.0384), mean KLD 0.007969, same top token 96.09%, 24.4 tokens.
- P9-AC9 (87 pool triples, 1,827 clue contexts, relative scoring): same winner as FP32 for F16 100.00%, **Q8_0 99.12% (pass)**, **Q4_K_M 97.10% (fail; threshold 98%)**. Mean |Δ log-odds| is 0.032 for Q8_0 and 0.205 for Q4_K_M. The threshold is not changed.
- The pre-tokenizer hash for the real tokenizer is pinned in `scripts/convert_with_edgelm_pretok.py` (`9b8646b2…` → "gpt-2").

**Decision.** The Android app ships **one model file, Q8_0** (`edgelm-100m-q8_0.gguf`, sha `04ad8072…`), for both story continuation and Tug of Words. Q8_0 passes every Phase 9 criterion, including the game check, and 107 MB is acceptable on a phone. Q4_K_M is not used in the app. It stays a measured result in the reports, where the README shows its failed P9-AC9.

**Consequences.**
- Phase 10 bundles Q8_0 only. On-device speed and memory are measured for Q8_0. If Q8_0 is too slow on the target phone, that is a new decision recorded in an ADR, not a silent switch to Q4_K_M.
- The README and MODEL_CARD (Phase 11) report all three formats from the results JSON, including the Q4_K_M P9-AC9 failure.
- Desktop numbers are from Docker on WSL2 (AMD Ryzen 7 7435HS, 16 logical CPUs). At 4 threads, Q8_0 generates 218.7 tok/s.

## ADR-026: Phase 10 scope: the Tug of Words game screen, its acceptance criteria and Q8_0 (2026-12-26, Phase 10)

**Status: accepted by the owner as drafted by Claude (2026-12-26).** Amendment A1 (ADR-022) requires the game screen's criteria to be written at the start of Phase 10 from the Phase 8b results. ADR-023 and ADR-025 set what those results allow.

**Changes to the roadmap's Phase 10.**
1. **Model file.** The app bundles `edgelm-100m-q8_0.gguf` (ADR-025), not Q4_K_M. Wherever Phase 10 says Q4_K_M (asset name, installer, profiling), read Q8_0. The SHA-256 comes from `benchmarks/results/quant_files.json`.
2. **Two screens.** The **game** is the headline screen; **story continuation** is a second tab. P10-AC1..7 apply unchanged to the story screen.
3. **JNI.** Besides the roadmap's `generate`, one scoring call: `scorePair(handle, context, wordA, wordB) -> Double`. It tokenizes `context` with BOS, decodes it, and returns log P(" "+wordA) − log P(" "+wordB) at the last position. Both words must be single tokens, as in Phase 8b; an error is returned otherwise.

**Game rules (from ADR-023; pass-and-play on one phone, no network).**
- A round uses one frame from `game_pool.jsonl` (87 triples, bundled as an asset with its SHA-256 checked on first run). Team A pulls toward word a, team B toward word b. The pool's own clues are not shown; players write their own.
- Teams take turns typing one clue sentence each, 3 turns per team by default. The model reads all clues so far, then the frame.
- The **rope position** is the relative score s(clues + frame) − s(frame) in nats, drawn as a tug-of-war bar. After the last turn, the sign decides the winner. A score of exactly 0 is a draw.
- A clue is **rejected before scoring** if it contains either target word under the Phase 8b leak rule (`steering.leaks`: a word that starts or ends with a target), if it is empty, or if it is longer than 120 characters.
- **Honest labels in the app**, from the Phase 8b and 8c results: a short "how it works" note says the model mostly follows which words go together, so plain "not X" clues usually do not work (ADR-023 result). Small moves are noise: neutral sentences tilted the odds by more than 2:1 in 47.9% of cases (`relative_scoring.json`). The bar therefore marks ±ln 2 as a "too close to call" zone.

**New acceptance criteria (P10-AC8 to AC12).**
- **P10-AC8 (scoring parity):** on the 87 pool triples' 22 Phase 8b contexts (1,914), `scorePair` on the phone gives the same winner sign as the desktop Q8_0 GGUF (`edgelm-logits`, Phase 9) in at least 98% of the 1,827 clue contexts. The mean |Δ log-odds| is recorded in `android_<device>.json`. ARM and x86 SIMD may differ slightly, which the 98% allows.
- **P10-AC9 (rules):** unit tests (JVM, fake engine) cover the leak rule on the Phase 8b test cases (for example `doorbell` leaks `door`, `careful` leaks `car`), turn order, the 3-turn limit, the winner and draw rule, and that a rejected clue costs no turn.
- **P10-AC10 (latency):** on the device, the median time from submitting a clue to the bar moving is recorded over 20 clues (Release build, the Phase 10 profiling protocol). It is reported, not thresholded; a 1-second target is noted as [ESTIMATE] only.
- **P10-AC11 (robustness):** 10 complete games, a screen rotation mid-round, and emoji clues run with no crash; the pool asset's SHA-256 is verified.
- **P10-AC12 (honesty):** the "how it works" note and the ±ln 2 zone are present, and the README (Phase 11) reports the Phase 8b failure, ADR-023 and P9-AC9 as written in those ADRs.

**Needs a device.** P10-AC3, 4, 6, 7, 8, 10 and 11 need a physical arm64 phone over USB debugging. Builds and unit tests (AC1, AC2, AC9) do not.

## ADR-027: The storybook interface: Bears vs Foxes (2026-12-26, Phase 10)

**Status: accepted by the owner (2026-12-26), who approved the look from the playable mockup in `docs/ui_mockup/index.html`; this text is drafted by Claude.** ADR-026 specifies a working game screen but not how it looks. This ADR adds the interface scope. The rules, scoring, model file and P10-AC1 to AC12 do not change.

**Changes.**
1. **Look.** A daytime storybook scene in one light palette. Team A is the **Bears** (blue), team B the **Foxes** (red), and a frog referee explains what happened. The code keeps `Team.A` and `Team.B`.
2. **Home screen.** The app opens on a home screen with one button for the game and one for story continuation. This replaces ADR-026's tabs. The game stays the first choice.
3. **Bundled fonts.** Baloo 2 and Nunito (SIL OFL 1.1) ship in `res/font`, with their licences in `assets/licenses`. Nothing is downloaded.
4. **Drawing.** Scenes, characters and the rope are drawn in Compose. A Lottie dependency is added only if a later step needs it.
5. **Feedback.** Vibration uses the system's touch feedback, so it needs no permission. Three short sounds, made by `scripts/make_sounds.py`, are off until the player turns them on.

**Rules the interface keeps.**
- The rope position is the relative score, and the puddle's two posts mark ±ln 2. A finish inside that zone is shown as a close one, with no confetti.
- The "how it works" note stays one tap away on the game screen. The pool's own clues are never shown.
- Story mode stays labelled as story continuation, not chat, with its speed figures available.

**Order.** Foundation (theme, fonts, buttons, home, navigation), game screen, celebrations, story screen. Profiling (P10-AC6 and AC10) runs after the interface is finished. For AC10, the time is taken to the bar's first movement, not to the end of its animation.

**New acceptance criteria.**
- **P10-AC13 (still offline):** the merged manifests of both variants have no `INTERNET` permission after the interface work.
- **P10-AC14 (motion):** with the phone's "remove animations" setting on, every screen works and no information is lost.
- **P10-AC15 (readability):** text and ground colour pairs in the theme have a contrast of at least 4.5:1 (unit test), and every screen is usable at the largest system font size.

## ADR-028: Model licence and publishing (2026-12-26, Phase 11)

**Status: accepted by the owner (2026-12-26); drafted by Claude.**

- **Licence.** The model weights are released under Apache-2.0, the same as the code. The training data is CDLA-Sharing-1.0 (ADR-007), which we read as placing no conditions on models trained on the data. This is our reading, not legal advice. Story text inside the evaluation files stays under CDLA-Sharing-1.0.
- **Rendered docs.** `README.md` and `MODEL_CARD.md` come from `docs/templates/` through `scripts/render_docs.py`. CI fails if they differ from the results JSON.
- **File hashes.** `benchmarks/results/release_files.json` is a new manifest of the published files. No existing results file was changed.
- **llama.cpp command.** The usage example uses `llama-completion`, which was built and tested at `b13683`. The roadmap's `llama-cli` was not built.
