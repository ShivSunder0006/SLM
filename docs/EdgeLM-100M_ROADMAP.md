# EdgeLM-100M: Implementation Roadmap

**How numbers are labeled in this document**
- No label: exact arithmetic, such as parameter counts from the formulas shown or bytes = params × bytes/param. These are computed, not measured.
- `[ESTIMATE]`: a reasoned guess, with the reasoning shown. Never copy one into the README or model card.
- `[TO MEASURE]`: a placeholder that a phase must fill with a measured value.

---

## 0. Problems in the brief and how this plan fixes them

These are places where the brief, taken literally, is wrong or would cause failures. The plan below already includes each fix.

| # | Issue in brief | Why it's a problem | Fix adopted |
|---|---|---|---|
| 1 | Training target of 300M tokens | The compute budget supports roughly 1.3–3B tokens (see §1.2). The real limit is the data, about 0.5B unique tokens. 300M tokens would leave about 75% of the full-pretrain budget unused. | Train for **2–3 epochs, about 1.0–1.5B tokens** `[ESTIMATE]`. The final count comes from throughput measured in the pilot. |
| 2 | "Resume exactly" | CUDA kernels such as the memory-efficient SDPA backward and atomics are not bit-deterministic, so GPU resume can never be bit-exact. | "Exact" means: identical data order and identical optimizer, scaler, scheduler and RNG state. Bit-exact equality is tested on CPU (gloo, FP32) in CI. On GPU, the check is loss continuity within tolerance. |
| 3 | Equal-compute ablations with 4 GPU-hours | Ablations at 100M scale would cost about 1–2 h each, so only 2–3 short, noisy runs would fit. | Run the ablations on a **17.3M proxy** with matched parameters and FLOPs, plus a short **100M LR-stability probe**. Transfer to 100M is a stated caveat. |
| 4 | Pushing checkpoints to the HF Hub regularly | Each checkpoint is about 1.21 GB (computed: 100.69M × 4 B × 3 for weights plus two Adam moments). Git-LFS keeps every overwritten version, so 30+ uploads add up to tens of GB of history. | Upload every ~30 min to a **private** repo and squash its history after each upload. If squashing isn't available, delete stale revisions instead (see Phase 4). |
| 5 | "llama.cpp conversion script" treated as plug-and-play | `convert_hf_to_gguf.py` identifies BPE pre-tokenizers by a hash of tokenizer output. A custom vocabulary produces an unknown hash, and the converter refuses it. | Build a byte-level BPE with the **GPT-2 regex**. A wrapper script maps our hash to the `gpt-2` pre-tokenizer, and a 100% tokenizer-parity test against `llama-tokenize` justifies that mapping. The dry run happens on Day 2 with random weights. |
| 6 | Comparing PyTorch perplexity with llama.cpp perplexity | `llama-perplexity` scores only the second half of each `n_ctx` chunk, which is a different protocol from document-level PPL. | Use two protocols. "doc" is the primary metric. "llamacpp" mirrors `perplexity.cpp` at the pinned tag and is used only for cross-runtime and quantization comparisons. |
| 7 | "Compose chat UI" | The model is not instruction-tuned. A chat UI would misrepresent what it can do. | Build a **story-continuation UI** with prompt, stream, stop and stats. Don't build a chat template. |
| 8 | Q4_K_M listed without dimension constraints | k-quants need every tensor row length to be divisible by 256. Other shapes silently fall back to other quant types. | All 100M inner dimensions are multiples of 256: 768, 2048 and 256. |
| 9 | Workspace path `c:\Machine Learning\Projects\SLM Training` | Spaces in paths break NDK/CMake builds, and Windows path-length limits break deep Gradle trees. | Clone the repo to **`C:\dev\EdgeLM-100M`**. |
| 10 | Kaggle quota for "T4 ×2" | The plan assumes quota is counted per session-hour, not per GPU. If T4 ×2 burns quota at 2×, the plan breaks. | **Check this on Day 1:** run a 10-minute T4 ×2 session and watch the quota meter (Phase 1, P1-AC6). |

---

## 1. Feasibility review

### 1.1 Tokens per parameter

- Chinchilla-optimal is about 20 tokens per parameter, which is **about 2B tokens** for 100M parameters. The brief's 300M tokens is **3 tokens per parameter**.
- TinyStories is about 0.5B tokens in total `[ESTIMATE]`: about 2.2 GB of V2-GPT4 text at about 4.2 characters per token with an 8K BPE vocabulary. Phase 2 measures the actual figure `[TO MEASURE]`.
- **Options**
  - **(a) Multiple epochs.** The data-constrained scaling results of Muennighoff et al. (2023) found up to about 4 epochs of repeated data nearly as good as fresh data.
  - **(b) A smaller model.** It would be closer to compute-optimal, but it changes the project's identity and its on-device story.
  - **(c) Accept under-training at 300M.** This wastes most of the 18 h budget.
- **Recommendation: (a), multiple epochs.** Target `min(4 epochs, 0.85 × measured_tok/s × 16.5 h)`, which is expected to be **2–3 epochs, about 10–15 tokens per parameter** `[ESTIMATE]`.
  - Guard against overfitting by tracking the val–train gap at each epoch boundary. If val loss rises across a boundary, stop at that epoch and keep the best-val checkpoint.
- **Expectation `[ESTIMATE]`:** TinyStories is a narrow distribution, so 100M parameters will likely give diminishing returns over 15–30M models. Measuring this (`experiments/scaling/`) is itself a portfolio result. Don't hide it.

### 1.2 Throughput on 2× T4

**Inputs:**
- FLOPs per token for training ≈ 6N + 12·L·d·T.
- N = 100,687,104. This counts the LM-head matmul and the tied embedding once; the input lookup does no matmul.
- 6N = 604.1 MFLOP. The attention term is 12 × 15 × 768 × 512 = 70.8 MFLOP.
- Total ≈ **0.675 GFLOP per token**.

**Per-GPU sustained rate `[ESTIMATE]`: 8–20 TFLOPS.** That is 12–30% of the 65 TFLOPS FP16 tensor-core peak, for three reasons:
- The 70 W power cap causes clock throttling under sustained load.
- 768-wide GEMMs are small.
- Elementwise operations (RMSNorm, RoPE, SwiGLU) are unfused in eager mode.
- SDPA dispatches to the memory-efficient backend on sm75. Flash attention needs sm80+.

**Resulting throughput `[ESTIMATE]`:**
- Per GPU: 12K–30K tokens/s.
- 2× T4 with DDP: **about 20K–50K tokens/s**. That assumes about 90% DDP efficiency, with all-reduce once per optimizer step thanks to `no_sync()`.

**Is 18 h enough?**
- After setup, compile, eval and upload overhead, the effective training time is about 16.5 h.
- At 20K tokens/s that gives about 1.2B tokens. At 50K tokens/s it gives about 3.0B tokens `[ESTIMATE]`.
- **300M tokens would take only about 1.7–4.2 h.**
- **Verdict:** 18 h is ample. The data supply is the binding constraint, not compute.

### 1.3 Recommended architecture (default: `configs/edgelm_100m.yaml`)

| Field | Value | Reason |
|---|---|---|
| vocab_size | 8192 | TinyStories has a tiny vocabulary. This keeps the embedding share small (6.3%) and fits in uint16 shards. |
| d_model | 768 | 3 × 256, so it is k-quant friendly. |
| n_layers | 15 | Lands at about 100M parameters with GQA. |
| n_heads / head_dim | 12 / 64 | Standard. |
| n_kv_heads | 4 (GQA, 3 query heads per KV head) | Makes the KV cache 3× smaller. Phase 6 tests this. |
| ffn_dim (SwiGLU) | 2048 | 8/3 × 768, and a multiple of 256. |
| context | 512 | Most stories are shorter (Phase 2 measures p95 `[TO MEASURE]`). Attention cost is about 10% of FLOPs. |
| rope_theta / norm_eps | 10000 / 1e-5 | Llama defaults. |
| tie_embeddings | true | Phase 6 tests this. |
| bias / dropout | none / 0.0 | Llama-compatible. Dropout is 0 for pretraining. |

**Parameter math**

| Component | Formula | Params |
|---|---|---|
| q_proj | 768 × 768 | 589,824 |
| k_proj, v_proj | 2 × 768 × (4 × 64) | 393,216 |
| o_proj | 768 × 768 | 589,824 |
| SwiGLU (gate, up, down) | 3 × 768 × 2048 | 4,718,592 |
| 2 × RMSNorm | 2 × 768 | 1,536 |
| **Per layer** | | **6,292,992** |
| 15 layers | | 94,394,880 |
| Embedding | 8192 × 768 | 6,291,456 |
| Final norm | | 768 |
| **Total, tied** | | **100,687,104** |
| **Total, untied** (+ lm_head) | | **106,978,560** |

**Fallback if Phase 6 rejects GQA: MHA with L = 13.**
- Per layer: 7,079,424. Total tied: **98,324,736**. Total untied: 104,616,192.

**KV cache at 512 context, FP16:**
- GQA-15: 2 × 15 × 512 × 256 × 2 B = 7.9 MB.
- MHA-13: 20.4 MB.
- Both are trivial on a phone. GQA's real benefit here is fewer bytes per decode step.

**Smaller configurations**

| Config | Shape | Params (tied) |
|---|---|---|
| Pilot (`pilot_10m.yaml`) | d 384, L 6, H 6, KV 2, ffn 1024 | 12,587,904 |
| Ablation proxy, GQA | d 384, L 9, H 6, KV 2, ffn 1024 | 17,308,800 |
| Ablation proxy, MHA | d 384, L 8, H 6, KV 6, ffn 1024 | 17,308,032 (matched to within 768 params) |

### 1.4 Expected GGUF sizes `[ESTIMATE]`

| Format | Bits/weight | Size | Reasoning |
|---|---|---|---|
| F16 | 16 | ~202 MB | 100.69M × 2 B, plus F32 norms and about 1 MB of tokenizer metadata. |
| Q8_0 | 8.5 | ~108 MB | 34 bytes per block of 32 weights. |
| Q4_K_M | ~4.9–5.6 average | ~60–70 MB | Q4_K is 4.5 bpw, and about half the layers' attn_v and ffn_down are upgraded to Q6_K (6.56 bpw). The tied embedding/output tensor is stored at 4.5–6.6 bpw depending on llama-quantize rules. |

On-device RAM: about 70 MB of mmapped weights, 8 MB of KV cache and tens of MB of compute buffers, so **about 150–250 MB PSS** `[ESTIMATE]`.

### 1.5 Top 5 risks

| # | Risk | Impact | Mitigation |
|---|---|---|---|
| 1 | The GGUF converter rejects the custom BPE, or llama.cpp tokenizes differently from HF. | Export is blocked, or the model produces garbage on device. | GPT-2-regex byte-level BPE, no HF normalizer, and a wrapper that maps our pre-tokenizer hash to `gpt-2`. The 100% `llama-tokenize` parity test is a hard gate. The **Day-2 export dry run** uses random weights. |
| 2 | A Kaggle session dies, or the resume code is buggy. | Lost GPU-hours, or a corrupted run. | Atomic checkpoints every ~30 min, a background upload to the HF Hub, a CPU bit-exact resume test in CI, a GPU kill/resume test in the pilot, and graceful stop before the 12 h cap. |
| 3 | FP16 instability: overflow, loss spikes or scaler collapse. | Divergence after several hours of training. | FP32 RMSNorm and loss. The residual stream stays FP32 under autocast (don't call `.half()`). Gradient clipping at 1.0, the LR probe, monitoring of scale and skipped steps, and rollback rules. Don't add QK-norm: it breaks Llama and llama.cpp compatibility. |
| 4 | Throughput below estimate. | Fewer tokens. | The token budget is computed from **measured** pilot throughput with a 15% margin. Quality doesn't depend on more than about 2 epochs. |
| 5 | Android NDK/JNI friction: API churn, ABI problems, slow debug builds. | The deadline slips. | One pinned llama.cpp tag for the converter, quantizer, benchmarks and app. Arm64-v8a only. Native code always built in Release. Start Day 3 and get pilot text on device by Day 4, in parallel with training. |

---

## 2. Global conventions (apply to every phase)

**Package layout.** This is a deliberate one-level change to the brief's repo structure: code lives in **`src/edgelm/{data,tokenizer,model,training,evaluation,inference,export,utils}/`**.
- A src-layout package needs a real package name. `import src.model` is fragile.
- Everything else follows the brief.

**Added directories**

| Directory | Purpose |
|---|---|
| `third_party/llama.cpp` | Pinned submodule. The single source for the converter, quantizer, desktop benchmarks and Android. |
| `benchmarks/results/` | Machine-readable results. These are the only source for numbers in the docs. |
| `benchmarks/prompts/` | Fixed evaluation prompts. |
| `docs/templates/` | README and model-card templates. |

**Naming.** Module attribute names match HF Llama exactly: `model.embed_tokens`, `model.layers.{i}.self_attn.{q,k,v,o}_proj`, `model.layers.{i}.mlp.{gate,up,down}_proj`, `model.layers.{i}.{input,post_attention}_layernorm`, `model.norm`, `lm_head`. This makes HF export a no-op rename.

**RoPE convention.** Use HF `rotate_half`, the non-interleaved form. llama.cpp's converter applies its own Q/K permutation from the HF layout, so the HF layout is the only one we need.

**Special tokens:** `<|bos|>` = 0, `<|eos|>` = 1, `<|pad|>` = 2 (never a training target). Each story is encoded as `[BOS] story [EOS]`. BOS is added by the tokenizer post-processor; EOS is appended by the data pipeline.

**Configs.** Strict YAML is loaded into dataclasses, and unknown keys are errors. `config_hash` covers semantic keys only: it excludes paths, logging and `max_session_hours`.

**Test markers:** `gpu`, `llamacpp`, `slow`. CI runs `pytest -m "not gpu and not llamacpp and not slow"`.

**Data hygiene.** All model and hyperparameter decisions use **val**. **Test** is evaluated once, in Phase 8, and that is logged.

**Results.** Every measured number goes to `benchmarks/results/*.json`. Docs are rendered from that JSON (Phase 11).

---

## 3. Phases

### Phase 1: Project foundation

**Goal**
Create the repo skeleton, packaging, strict config system, architecture spec, acceptance-criteria registry and CPU CI, so every later phase has fixed interfaces.

**Inputs / dependencies**
- This roadmap.
- Accounts: Kaggle (phone-verified, so GPU and internet are enabled), Hugging Face (write token), W&B (API key).

**Files created or modified**
- `pyproject.toml`, `README.md` (stub), `MODEL_CARD.md` (stub), `LICENSE` (Apache-2.0), `.gitignore`, `.gitmodules`
- `third_party/llama.cpp` (submodule pinned to a release tag `bNNNN`)
- `src/edgelm/__init__.py` and `src/edgelm/{data,tokenizer,model,training,evaluation,inference,export,utils}/__init__.py`
- `src/edgelm/utils/config.py`, `src/edgelm/utils/seed.py`
- `configs/pilot_10m.yaml`, `configs/edgelm_100m.yaml`, `configs/data_tinystories.yaml`
- `docs/ROADMAP.md` (this file), `docs/architecture_spec.md`, `docs/acceptance_criteria.md`, `docs/decisions.md`
- `scripts/check_env.py`
- `tests/conftest.py`, `tests/test_config.py`, `tests/test_env_smoke.py`
- `.github/workflows/ci.yml`, `benchmarks/results/.gitkeep`

**Implementation steps**
1. Clone the repo to `C:\dev\EdgeLM-100M` (a path with no spaces) and run `git init`. Add the llama.cpp submodule at the latest release tag, and record the tag and commit in `docs/decisions.md`.
2. Write `pyproject.toml`:
   - Runtime dependencies: `numpy`, `pyyaml`, `tokenizers`, `safetensors`, `huggingface_hub`, `wandb`, `tqdm`. Torch is **not** pinned; Kaggle supplies it.
   - Extras: `[dev]` = `pytest`, `ruff`, `transformers`; `[export]` = `transformers`, `gguf`.
   - Register the pytest markers.
3. Implement strict dataclass configs: `load_config`, dotted overrides, `config_hash`.
4. Write the three YAML configs with the values from §1.3 and the Phase 4 defaults.
5. Write `architecture_spec.md`, with the §1.3 tables and the §2 conventions, and `acceptance_criteria.md`, with every AC ID in this roadmap and a status column.
6. Write the CI workflow:
   - Runner: ubuntu-latest, Python 3.11.
   - Install the CPU torch wheel from the PyTorch CPU index, then `pip install -e .[dev]`.
   - Run `ruff check` and `pytest -m "not gpu and not llamacpp and not slow"`.
7. Write `scripts/check_env.py`. It prints the Python, torch, CUDA and cuDNN versions, the GPU names and count, free disk space on `/kaggle/working`, and the `tokenizers`/`safetensors`/`wandb` versions.
8. Manual Kaggle check: run a 10-minute T4 ×2 session that runs `check_env.py`, then check the quota meter. Record the Kaggle Python and torch versions, and the quota accounting, in `decisions.md`.

**Coding-agent prompt**
```
CONTEXT
You are setting up the repo for EdgeLM-100M: a ~100M-param Llama-compatible decoder-only LM
(RMSNorm, RoPE, SwiGLU, GQA) pretrained from scratch on TinyStories on Kaggle 2xT4 (FP16 autocast
+ GradScaler, PyTorch DDP via torchrun), exported to GGUF and run offline on Android via llama.cpp.
Repo root: C:\dev\EdgeLM-100M (no spaces in path). The Python package lives at src/edgelm/.

SCOPE (Phase 1 only): repo skeleton, packaging, strict config system, docs stubs, CI. Do NOT
implement data processing, model code, training, or anything outside this list.

FILES TO CREATE
pyproject.toml, .gitignore (ignore data/, artifacts/, ckpt/, wandb/, *.bin, *.gguf, android build dirs,
android/app/src/main/assets/*.gguf), LICENSE (Apache-2.0), README.md and MODEL_CARD.md (stubs
with a single line "Results pending - rendered from benchmarks/results in Phase 11"),
src/edgelm/__init__.py (+ empty __init__.py in data, tokenizer, model, training, evaluation,
inference, export, utils), src/edgelm/utils/config.py, src/edgelm/utils/seed.py,
configs/pilot_10m.yaml, configs/edgelm_100m.yaml, configs/data_tinystories.yaml,
docs/architecture_spec.md, docs/acceptance_criteria.md, docs/decisions.md, scripts/check_env.py,
tests/conftest.py, tests/test_config.py, tests/test_env_smoke.py, .github/workflows/ci.yml.

INTERFACES (src/edgelm/utils/config.py)
@dataclass(frozen=True) ModelConfig: vocab_size:int, d_model:int, n_layers:int, n_heads:int,
  n_kv_heads:int, ffn_dim:int, max_seq_len:int, rope_theta:float=10000.0, norm_eps:float=1e-5,
  tie_embeddings:bool=True, init_std:float=0.02
@dataclass(frozen=True) DataConfig: data_dir:str, seq_len:int, train_file:str="train.bin",
  val_file:str="val.bin", test_file:str="test.bin", meta_file:str="meta.json"
@dataclass(frozen=True) TrainConfig: seed:int, micro_batch_size:int, grad_accum_steps:int,
  total_tokens:int, lr_peak:float, lr_min:float, warmup_steps:int, weight_decay:float,
  beta1:float, beta2:float, eps:float, grad_clip:float, amp_dtype:str ("fp16"|"fp32"),
  compile:bool, eval_every:int, eval_batches:int, ckpt_every:int, keep_local_ckpts:int,
  ckpt_dir:str, hub_repo_id:str|None, max_session_hours:float
@dataclass(frozen=True) LogConfig: wandb_project:str, wandb_entity:str|None, run_name:str,
  log_every:int, wandb_enabled:bool=True
@dataclass(frozen=True) ExperimentConfig: model, data, train, log
def load_config(path:str, overrides:list[str]|None=None) -> ExperimentConfig
  - YAML top-level keys exactly {model,data,train,log}; unknown/missing keys -> ValueError naming
    the key; type check every field (int fields reject floats/strings; allow int for float fields).
  - overrides like "train.lr_peak=3e-4", values parsed with yaml.safe_load.
  - validate: d_model % n_heads == 0; n_heads % n_kv_heads == 0; amp_dtype in {"fp16","fp32"}.
def config_hash(cfg) -> str: sha256 hex of canonical JSON (sorted keys) EXCLUDING
  data.data_dir, train.ckpt_dir, train.hub_repo_id, train.max_session_hours, and all of log.*
def to_dict(cfg) -> dict
src/edgelm/utils/seed.py: def seed_everything(seed:int, rank:int=0) -> None (python, numpy, torch,
  cuda if available; effective seed = seed + rank).

CONFIG VALUES
edgelm_100m.yaml: model{vocab 8192, d_model 768, n_layers 15, n_heads 12, n_kv_heads 4,
  ffn_dim 2048, max_seq_len 512, tie true}; data{seq_len 512, data_dir /kaggle/input/edgelm-tinystories-v1};
  train{seed 1234, micro 32, accum 8, total_tokens 1000000000 (placeholder, finalized in Phase 7),
  lr_peak 6e-4, lr_min 6e-5, warmup 200, wd 0.1, beta1 0.9, beta2 0.95, eps 1e-8, clip 1.0,
  amp fp16, compile false, eval_every 100, eval_batches 16, ckpt_every 200, keep_local 2,
  ckpt_dir /kaggle/working/ckpt, hub_repo_id null, max_session_hours 8.6};
  log{wandb_project edgelm, run_name edgelm-100m, log_every 10}.
pilot_10m.yaml: d 384, L 6, H 6, KV 2, ffn 1024, ctx 512, tie true; micro 64, accum 1,
  total_tokens 200000000, lr 1e-3, lr_min 1e-4, warmup 100, ckpt_every 500; rest as above.
data_tinystories.yaml: a separate small schema (DataPrepConfig) is NOT needed yet; write it as
  plain YAML with keys documented in a comment header: hf_repo roneneldan/TinyStories, files
  [TinyStoriesV2-GPT4-train.txt, TinyStoriesV2-GPT4-valid.txt], revision PIN_ME, val_frac 0.005,
  test_frac 0.005, vocab_size 8192, tokenizer_sample_frac 0.25, shuffle_seed 1234, ngram_n 13,
  contamination_threshold 0.8.

DOCS
architecture_spec.md: the architecture table and parameter math (per layer 6,292,992; total tied
100,687,104; untied 106,978,560; MHA fallback L=13 tied 98,324,736; pilot 12,587,904), HF-identical
module naming, HF rotate_half RoPE convention, special token ids <|bos|>=0 <|eos|>=1 <|pad|>=2.
acceptance_criteria.md: a table with columns ID | Phase | Criterion | Status; seed it with
P1-AC1..P1-AC6 (text below) and leave a section per phase P2..P11 for later phases to fill.
decisions.md: ADR-style log; first entries: package layout src/edgelm, llama.cpp pinned tag,
torch not pinned (Kaggle provides it; install with --no-deps on Kaggle).

CI (.github/workflows/ci.yml): on push/PR; ubuntu-latest; python 3.11; pip install torch --index-url
https://download.pytorch.org/whl/cpu; pip install -e .[dev]; ruff check .; pytest -m "not gpu and
not llamacpp and not slow" -q. Checkout with submodules: false (CI must not need llama.cpp).

scripts/check_env.py: prints python/torch/CUDA/cuDNN versions, torch.cuda.device_count(), each GPU
name+memory, free disk of /kaggle/working (or cwd), versions of tokenizers/safetensors/wandb/
huggingface_hub; exits 0. Must not allocate GPU memory beyond device queries.

CONSTRAINTS: Python >=3.10; no torch pin in pyproject; ruff line length 100; no network in tests.

TESTS
tests/test_config.py: test_load_all_configs (every configs/*.yaml with model/data/train/log loads),
test_unknown_key_rejected, test_missing_key_rejected, test_type_validation, test_override_dotted,
test_invalid_head_ratio_rejected, test_config_hash_stable_across_key_order,
test_config_hash_changes_on_semantic_key, test_config_hash_ignores_paths_and_logging.
tests/test_env_smoke.py: test_package_imports (import edgelm and all subpackages).

DEFINITION OF DONE
pip install -e .[dev] works in a fresh venv with CPU torch; ruff clean; all tests pass; CI file valid;
docs contain the exact numbers above; nothing outside Phase 1 implemented.
```

**Agent tier**
CHEAP. This is routine scaffolding. The numbers and decisions are already fixed in this roadmap.

**Review prompt**
```
Review Phase 1 of EdgeLM-100M. Check: (1) config_hash excludes exactly the non-semantic keys
and is order-independent; (2) strict validation actually rejects unknown keys, wrong types, bad
head ratios; (3) YAML values match docs/architecture_spec.md (100M: d768 L15 H12 KV4 ffn2048
vocab8192 ctx512 tied); (4) CI never needs GPU, network, or the llama.cpp submodule; (5) the
submodule is pinned to a tag commit. Report concrete defects with file:line; do not restyle.
```

**Acceptance criteria**
- **P1-AC1:** `pip install -e .[dev]` succeeds in a clean Python 3.11 venv with CPU torch.
- **P1-AC2:** `load_config` rejects unknown keys and wrong types. `config_hash` is stable across key order, changes when a semantic key changes, and stays the same when an excluded key changes.
- **P1-AC3:** CI is green on `main`.
- **P1-AC4:** The parameter numbers in `architecture_spec.md` equal the values in §1.3.
- **P1-AC5:** `git submodule status` shows llama.cpp at the recorded tag commit.
- **P1-AC6 (manual):** Kaggle quota accounting for T4 ×2 is verified and recorded in `decisions.md`.

**Tests**

| Test | What it asserts |
|---|---|
| `test_load_all_configs` | Every experiment config parses. |
| `test_unknown_key_rejected` | An unknown key raises `ValueError` with the key name. |
| `test_missing_key_rejected` | A missing key raises an error with the key name. |
| `test_type_validation` | `"32"` or `32.0` for an int field raises. |
| `test_override_dotted` | `train.lr_peak=3e-4` applies the override. |
| `test_invalid_head_ratio_rejected` | `n_heads=12, n_kv_heads=5` raises. |
| `test_config_hash_*` | The three hash properties in P1-AC2. |
| `test_package_imports` | All subpackages import. |

**Metrics tracked**
None.

**Compute budget**
0 GPU-h, local CPU. The Kaggle quota check costs about 0.15 h and comes out of contingency; it is effectively negligible.

**Time estimate**
3–4 h.

**Risks and fallbacks**
- Kaggle's torch version is too old (< 2.3): use `torch.backends.cuda` flags instead of `torch.nn.attention.sdpa_kernel` (Phase 3). Record the version.
- The quota is charged at 2× for T4 ×2: re-plan using a single T4 with 1.8× the throughput assumptions, or use the weekly reset.

---

### Phase 2: Data engineering

**Goal**
Turn raw TinyStories into clean, deduplicated, deterministically split, contamination-checked token shards with a trained 8K byte-level BPE tokenizer, all reproducible from a config.

**Inputs / dependencies**
- Phase 1: the package, `data_tinystories.yaml` and `seed.py`.

**Files created or modified**
- `src/edgelm/data/download.py`, `clean.py`, `split.py`, `contamination.py`, `shards.py`, `stats.py`
- `src/edgelm/tokenizer/special_tokens.py`, `train_tokenizer.py`, `hf_files.py`
- `scripts/prepare_data.py`, `scripts/verify_shards.py`
- `notebooks/kaggle/00_data_prep_cpu.ipynb`
- `docs/data_card.md`
- `tests/test_data_clean.py`, `test_split.py`, `test_contamination.py`, `test_tokenizer.py`, `test_shards.py`

**Implementation steps**
1. **Download.** Fetch `TinyStoriesV2-GPT4-{train,valid}.txt` from the HF dataset `roneneldan/TinyStories` with `hf_hub_download` at a **pinned revision** (a commit SHA). Record each file's SHA-256.
   - V2-GPT4 contains only the higher-quality GPT-4 stories.
   - Check the dataset license on the dataset card and record it.
2. **Parse.** Split on lines containing `<|endoftext|>`.
3. **Normalize.**
   - Apply Unicode NFC.
   - Map known mojibake (for example `â€™` → `'`) and curly quotes, dashes and ellipses to ASCII.
   - Collapse runs of spaces, keep single `\n` paragraph breaks, and strip.
4. **Filter.**
   - Drop stories under 50 characters.
   - Drop stories longer than the p99.9 character length (computed in pass 1 and stored).
   - Drop stories with any character outside printable ASCII plus `\n` after mapping. If more than 1% of stories would be dropped, stop and report.
   - Log counts at every stage.
5. **Exact dedup.** Key = SHA-1 of the lowercased, whitespace-collapsed text. Keep the first occurrence.
6. **Split.**
   - Pool the official train and valid files, because the official valid split overlaps train.
   - `bucket = int(key[:8], 16) % 10000`. Bucket < 50 goes to test, < 100 to val, everything else to train. Each eval split is 0.5%.
   - This assignment is deterministic and independent of input order.
7. **Contamination check.**
   - Build word-level 13-grams (lowercased, punctuation stripped) and hash them with `blake2b` (8-byte digest).
   - For each val and test story, compute *coverage*: the fraction of its 13-grams that appear anywhere in train. Build a set of eval hashes, stream train once, and mark hits.
   - **Drop** eval stories with coverage ≥ 0.8. Don't move them to train.
   - Report the coverage histogram and the mean 13-gram overlap.
   - TinyStories is formulaic, so expect high *partial* overlap. That is descriptive and not a defect.
8. **Tokenizer.**
   - Train an HF `tokenizers` BPE on a deterministic 25% bucket sample of **train only**.
   - Use `pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)` (GPT-2 regex), `decoders.ByteLevel()`, and **no normalizer**.
   - Settings: vocab 8192, `min_frequency=2`, `initial_alphabet=ByteLevel.alphabet()`, specials `<|bos|>`, `<|eos|>`, `<|pad|>` at ids 0, 1, 2.
   - Post-processor: `TemplateProcessing(single="<|bos|> $A")`.
   - Write HF files:
     - `tokenizer.json`
     - `tokenizer_config.json`: `PreTrainedTokenizerFast`, `bos`/`eos`/`pad` tokens, `add_bos_token: true`, `add_eos_token: false`, `model_max_length: 512`, `clean_up_tokenization_spaces: false`.
     - `special_tokens_map.json`
9. **Shards.**
   - Shuffle the train stories with seed 1234 before packing. Keep val and test in hash order.
   - Encode each story as `encode(story).ids + [EOS]` (BOS comes from the post-processor).
   - Write `{split}.bin` as a uint16 memmap, plus `{split}_doc_offsets.npy` (int64 start offsets).
   - Write `meta.json` with: vocab size, dtype, token and document counts per split, file SHA-256s, the tokenizer SHA-256, the source revision, the seeds and the filter counts.
   - Write `test.txt` (stories joined with `\n\n`) for `llama-perplexity`.
10. **Stats.** Record characters per token, per-story token-length p50/p90/p95/p99, and unigram entropy of train tokens (the pilot's sanity bound). Write these to `docs/data_card.md` and `meta.json` `[TO MEASURE]`.
11. Develop locally on a 1% sample. Run the full pipeline in the **Kaggle CPU notebook**, which uses no GPU quota, and publish the output as the Kaggle Dataset `edgelm-tinystories-v1`.
12. **`verify_shards.py`.** It checks:
    - SHA-256s against `meta.json`.
    - Every token id is below `vocab_size`.
    - Every document starts with BOS and ends with EOS (using the offsets).
    - Counts match `meta.json`.

**Coding-agent prompt**
```
CONTEXT
EdgeLM-100M: ~100M-param Llama-style LM trained from scratch on TinyStories (Kaggle 2xT4), later
exported to GGUF for llama.cpp on Android. Package: src/edgelm/. Strict configs in configs/.
Phase 1 (scaffolding, config loader, seed utils) is done. Data config: configs/data_tinystories.yaml.

SCOPE (Phase 2 only): download, clean, dedup, split, contamination check, BPE tokenizer training,
uint16 memmap shards, stats, verification. Do NOT write model, training, or evaluation code.

FILES
src/edgelm/data/{download.py, clean.py, split.py, contamination.py, shards.py, stats.py}
src/edgelm/tokenizer/{special_tokens.py, train_tokenizer.py, hf_files.py}
scripts/prepare_data.py (CLI: --config configs/data_tinystories.yaml --raw-dir --out-dir
  [--sample-frac 0.01 for dev]) ; scripts/verify_shards.py (CLI: --data-dir)
notebooks/kaggle/00_data_prep_cpu.ipynb (CPU notebook: pip install -e . --no-deps, run
  prepare_data, verify_shards, list outputs in /kaggle/working/out)
docs/data_card.md (filled by stats output)
tests/test_data_clean.py, test_split.py, test_contamination.py, test_tokenizer.py, test_shards.py

INTERFACES
special_tokens.py: BOS="<|bos|>", EOS="<|eos|>", PAD="<|pad|>"; BOS_ID=0, EOS_ID=1, PAD_ID=2
download.py: download_raw(hf_repo:str, files:list[str], revision:str, out_dir:Path) -> dict[str,str]
  (filename -> sha256); refuse revision "PIN_ME".
clean.py: iter_stories(path:Path) -> Iterator[str] (split on lines equal to "<|endoftext|>");
  normalize_story(text:str) -> str (NFC; mojibake map; curly quotes/dashes/ellipsis -> ASCII;
  collapse spaces; keep single "\n"; strip); is_allowed_charset(text) -> bool (printable ASCII + "\n").
split.py: story_key(text:str) -> str (sha1 hex of lowercase whitespace-collapsed text);
  assign_split(key:str, val_frac=0.005, test_frac=0.005) -> Literal["train","val","test"]
  (bucket = int(key[:8],16) % 10000; bucket < test_frac*1e4 -> test; < (test+val)*1e4 -> val).
contamination.py: ngram_hashes(text:str, n:int=13) -> np.ndarray[uint64] (lowercase, strip
  punctuation, whitespace tokens, blake2b digest_size=8); compute_coverage(eval_docs:list[str],
  train_iter:Iterable[str], n=13, workers:int=4) -> np.ndarray[float] (per eval doc fraction of its
  n-grams present in train; docs with < n words get coverage computed on the whole doc as one gram);
  ContaminationReport dataclass (n_eval, n_flagged, threshold, histogram, mean_coverage).
train_tokenizer.py: train_bpe(texts:Iterable[str], vocab_size:int=8192, min_frequency:int=2)
  -> tokenizers.Tokenizer (BPE model; pre_tokenizer ByteLevel(add_prefix_space=False,
  use_regex=True); decoder ByteLevel; NO normalizer; special tokens first so ids are 0,1,2;
  initial_alphabet=ByteLevel.alphabet(); post_processor TemplateProcessing(single="<|bos|> $A",
  special_tokens=[("<|bos|>",0)])). load_tokenizer(dir:Path) -> tokenizers.Tokenizer.
hf_files.py: write_hf_tokenizer_files(tok, out_dir) -> writes tokenizer.json,
  tokenizer_config.json (tokenizer_class PreTrainedTokenizerFast, bos/eos/pad tokens,
  add_bos_token true, add_eos_token false, model_max_length 512,
  clean_up_tokenization_spaces false), special_tokens_map.json.
shards.py: write_shard(docs:Iterable[list[int]], path:Path) -> ShardInfo(n_tokens, n_docs, sha256,
  offsets_path); open_shard(path) -> np.memmap[uint16]; read_meta(dir) -> dict.
  Each doc is tok.encode(story).ids + [EOS_ID] (BOS already present from post-processor). Assert
  max id < 65536 and < vocab_size.
stats.py: length_percentiles(offsets) ; chars_per_token ; unigram_entropy(memmap) -> nats.

PIPELINE (prepare_data.py): download -> parse/normalize/filter (log counts per stage; abort if
charset filter drops >1%) -> exact dedup -> split -> contamination (drop eval docs with coverage
>= 0.8; never move them to train) -> train tokenizer on 25% bucket sample of TRAIN ONLY ->
shuffle train docs (np.random.default_rng(1234)) -> write train/val/test .bin + offsets ->
write test.txt (test stories joined by "\n\n") -> meta.json (all counts, sha256s, tokenizer sha256,
revision, seeds, thresholds) -> contamination_report.json -> stats into docs/data_card.md.
Must be deterministic: running twice yields byte-identical outputs.

CONSTRAINTS: Kaggle CPU (4 cores, ~30 GB RAM): stream files, never hold all token ids in a Python
list; use tok.encode_batch in chunks. No network in tests (tests use synthetic strings).

TESTS
test_data_clean.py: test_normalize_mojibake, test_normalize_quotes_to_ascii,
  test_whitespace_collapse_keeps_newlines, test_charset_filter.
test_split.py: test_assign_split_deterministic, test_split_order_independent,
  test_split_fractions_approx (100k synthetic keys within +-10% relative of 0.5%),
  test_duplicates_same_split.
test_contamination.py: test_exact_duplicate_coverage_one, test_unrelated_doc_coverage_zero,
  test_short_doc_handling, test_hashes_stable_across_processes.
test_tokenizer.py: test_special_ids, test_roundtrip_ascii (decode(encode(s)) == s on 200 synthetic
  stories incl. punctuation/newlines/digits), test_bos_prepended, test_autotokenizer_loads_and_matches
  (skip if transformers missing).
test_shards.py: test_write_read_roundtrip, test_docs_bos_eos_boundaries, test_meta_sha256,
  test_determinism_two_runs (tiny corpus, byte-identical).

DEFINITION OF DONE
All tests pass in CI; a 1% local run completes and verify_shards passes; outputs and meta.json
schema documented in docs/data_card.md; nothing outside Phase 2 implemented.
```

**Agent tier**
CHEAP. This is standard data plumbing. A STRONG review covers determinism and leakage.

**Review prompt**
```
Audit EdgeLM-100M Phase 2. Look for: any path where val/test text influences the tokenizer or
train shards; split assignment depending on input order; nondeterminism (set iteration, Python
hash(), unseeded shuffles, multiprocessing order); BOS/EOS placement errors; uint16 overflow;
contamination coverage math errors (double counting, short docs). Verify that the HF tokenizer
has no normalizer and uses ByteLevel(use_regex=True) - llama.cpp compatibility depends on it.
Run prepare_data twice on a sample and diff the sha256s.
```

**Acceptance criteria**
- **P2-AC1:** Running `prepare_data` twice produces byte-identical outputs (SHA-256s equal).
- **P2-AC2:** No exact-duplicate keys cross splits, and no remaining eval story has coverage ≥ 0.8.
- **P2-AC3:** `decode(encode(s)) == s` for 100% of 10,000 sampled val stories.
- **P2-AC4:**
  - Vocab size is 8192, and the special-token ids are 0, 1, 2.
  - `AutoTokenizer.from_pretrained(dir)` gives the same ids as `tokenizers` on 1,000 stories.
- **P2-AC5:** `verify_shards` passes, and the maximum token id is below 8192.
- **P2-AC6:** `meta.json` records that the tokenizer source is the train split only.
- **P2-AC7:** `data_card.md` lists measured counts per filter stage, token-length percentiles and token totals.

**Tests**
Listed in the prompt. Each asserts exactly what its name says.

**Metrics tracked**
- Stories per filter stage.
- Tokens per split `[TO MEASURE]`.
- Characters per token.
- p50/p95/p99 story length.
- Contamination flagged count and coverage histogram.
- Unigram entropy.

**Compute budget**
0 GPU-h. The full run is on a Kaggle CPU notebook: about 1–2 h unattended `[ESTIMATE]`.

**Time estimate**
5 h active.

**Risks and fallbacks**
- Tokenizer training runs out of RAM: reduce the sample to 10%.
- The contamination scan is too slow: use 4 worker processes on train chunks, or hash with `xxhash` if installed. The pipeline stays deterministic.
- The charset filter drops more than 1%: inspect the dropped stories and extend the mapping table.
- The dataset revision changes: it's pinned, so this can't affect the run.

---

### Phase 3: Model implementation

**Goal**
Implement the Llama-compatible decoder in plain PyTorch, with HF-identical parameter names. Prove logits parity with HF `LlamaForCausalLM`, exact parameter counts, and safetensors I/O.

**Inputs / dependencies**
- Phase 1: configs and package.
- Phase 2: special-token ids (only constants are needed, not data).

**Files created or modified**
- `src/edgelm/model/normalization.py`, `rope.py`, `attention.py`, `feedforward.py`, `transformer.py`, `param_count.py`, `weights_io.py`
- `src/edgelm/inference/generate.py`
- `src/edgelm/export/hf_config.py` (only `to_llama_config`; Phase 9 uses it)
- `scripts/print_model_summary.py`
- `tests/test_model_components.py`, `test_param_count.py`, `test_hf_parity.py`, `test_generate.py`, `test_weights_io.py`

**Implementation steps**
1. **RMSNorm.** Compute in FP32 and return `weight * x_norm.to(input_dtype)`, matching HF.
2. **RoPE.** Use the `rotate_half` convention. Cache cos and sin as non-persistent buffers.
3. **Attention.**
   - `q_proj`, `k_proj`, `v_proj`, `o_proj` with no bias.
   - GQA via explicit `repeat_kv`.
   - `F.scaled_dot_product_attention(is_causal=True)`.
   - A `naive=True` path for tests.
4. **SwiGLU.** `down(silu(gate(x)) * up(x))`.
5. **Decoder layer.** Pre-norm residual blocks. Then `EdgeLMForCausalLM` with `.model` (the backbone) and `.lm_head`, and tying when configured.
6. **Initialization.**
   - Normal with std 0.02 for linear and embedding weights.
   - `o_proj` and `down_proj` use std 0.02/√(2L).
   - Norm weights start at 1.
7. **Loss.** Logits are cast to FP32 before cross-entropy. `ignore_index = -100`.
8. **Parameter counting.** An analytic count that equals the sum over unique parameters, with tied weights counted once.
9. **Safetensors I/O.** Drop `lm_head.weight` when tied (safetensors refuses shared tensors), and re-tie on load.
10. **`to_llama_config`.** Handle transformers versions where RoPE theta is `rope_theta` and versions where it lives in `rope_parameters`. Assert that the HF model's rotary `inv_freq` equals ours.
11. **Parity tests** against HF. Also add `generate()` without a KV cache (temperature, top-k, top-p, seeded `torch.Generator`, EOS stop).

**Coding-agent prompt**
```
CONTEXT
EdgeLM-100M: Llama-compatible decoder-only LM written from scratch in PyTorch (no transformers
model classes in training code). It must be numerically identical to HF LlamaForCausalLM given the
same weights, because we export via HF Llama format -> GGUF. Package src/edgelm/, configs via
edgelm.utils.config.ModelConfig (fields: vocab_size, d_model, n_layers, n_heads, n_kv_heads,
ffn_dim, max_seq_len, rope_theta, norm_eps, tie_embeddings, init_std). Special ids: bos 0, eos 1, pad 2.

SCOPE (Phase 3 only): model modules, param counting, weights I/O, a no-KV-cache generate(),
to_llama_config, tests. Do NOT write training loops, data loading, or export scripts.

FILES
src/edgelm/model/normalization.py, rope.py, attention.py, feedforward.py, transformer.py,
param_count.py, weights_io.py; src/edgelm/inference/generate.py; src/edgelm/export/hf_config.py;
scripts/print_model_summary.py; tests/test_model_components.py, test_param_count.py,
test_hf_parity.py, test_generate.py, test_weights_io.py

INTERFACES (module attribute names MUST match HF Llama so state_dict keys are identical)
class RMSNorm(nn.Module): __init__(dim:int, eps:float); forward(x): x32=x.float();
  x32 = x32 * rsqrt(mean(x32^2, -1, keepdim) + eps); return self.weight * x32.to(x.dtype)
class RotaryEmbedding(nn.Module): __init__(head_dim, max_seq_len, theta); buffers inv_freq, cos, sin
  (persistent=False); forward(seq_len:int, device, dtype) -> (cos, sin) shaped [T, head_dim]
def rotate_half(x); def apply_rotary(q, k, cos, sin) -> (q, k)   # HF convention, NOT interleaved
class Attention(nn.Module): attrs q_proj, k_proj, v_proj, o_proj (nn.Linear, bias=False);
  forward(x:[B,T,D], cos, sin, naive:bool=False) -> [B,T,D]; GQA via repeat_kv (expand+reshape)
  before SDPA; SDPA call: F.scaled_dot_product_attention(q,k,v, is_causal=True); naive path =
  explicit softmax with causal mask in float32.
class SwiGLU(nn.Module): attrs gate_proj, up_proj, down_proj (bias=False)
class DecoderLayer(nn.Module): attrs input_layernorm, self_attn, post_attention_layernorm, mlp
class EdgeLMBackbone(nn.Module): attrs embed_tokens, layers (nn.ModuleList), norm, rotary
class EdgeLMForCausalLM(nn.Module): attrs model (EdgeLMBackbone), lm_head (Linear, bias=False);
  if tie: lm_head.weight = model.embed_tokens.weight
  forward(input_ids:LongTensor[B,T], targets:LongTensor[B,T]|None=None) -> (logits, loss|None);
  loss = F.cross_entropy(logits.float().view(-1,V), targets.view(-1), ignore_index=-100)
  init: normal(0, init_std) for Linear/Embedding; o_proj and down_proj std = init_std/sqrt(2*n_layers);
  RMSNorm weight = 1. Never call .half() inside the model (autocast handles precision).
param_count.py: analytic_param_count(cfg) -> dict(total, embedding, non_embedding, per_layer,
  lm_head_extra); count_unique_parameters(model) -> int (dedupe by data_ptr)
weights_io.py: save_weights(model, path) (safetensors; drop "lm_head.weight" if tied; metadata
  {"format":"pt","edgelm_config": json}); load_weights(model, path, strict=True) (re-tie if tied)
export/hf_config.py: to_llama_config(cfg:ModelConfig) -> transformers.LlamaConfig with
  hidden_size, intermediate_size, num_hidden_layers, num_attention_heads, num_key_value_heads,
  head_dim=d_model//n_heads, max_position_embeddings, rms_norm_eps, vocab_size, hidden_act "silu",
  attention_bias False, mlp_bias False, tie_word_embeddings, bos_token_id 0, eos_token_id 1,
  pad_token_id 2, and RoPE theta. Inspect the installed transformers version: newer versions may
  take RoPE settings via `rope_parameters` instead of `rope_theta`; support both and add a test
  asserting HF rotary inv_freq == ours.
inference/generate.py: @torch.no_grad() generate(model, input_ids:[1,T], max_new_tokens:int,
  temperature:float=1.0, top_k:int|None=None, top_p:float|None=None, eos_id:int=1,
  generator:torch.Generator|None=None, greedy:bool=False) -> LongTensor; recompute full context
  each step (no KV cache), truncate context to max_seq_len, stop at eos.

CONSTRAINTS: torch SDPA only (no flash-attn, no custom kernels, no Triton); no biases; no dropout.

TESTS
test_model_components.py: test_rmsnorm_matches_reference_fp32, test_rmsnorm_dtype_preserved,
  test_rope_matches_hf_apply_rotary (import from transformers.models.llama.modeling_llama),
  test_sdpa_equals_naive (MHA and GQA, max abs < 1e-5 fp32), test_causality (changing token t
  does not change logits at positions < t), test_repeat_kv_shapes.
test_param_count.py: test_100m_tied == 100_687_104, test_100m_untied == 106_978_560,
  test_mha13_tied == 98_324_736, test_pilot == 12_587_904, test_proxy_gqa == 17_308_800,
  test_proxy_mha == 17_308_032, test_analytic_equals_counted (construct on meta device or CPU).
test_hf_parity.py: build tiny configs {GQA,MHA} x {tied,untied} (d=128, L=2, H=4, KV in {4,2},
  ffn=256, vocab=512, ctx=128); copy our state_dict into HF LlamaForCausalLM(to_llama_config(cfg))
  with load_state_dict(strict=True) (handle tie); compare logits fp32 CPU for seq lens {1,17,128},
  batch 2: assert max abs diff <= 1e-4. @slow variant: full edgelm_100m config, seq len 64.
  test_state_dict_keys_match_hf.
test_generate.py: test_greedy_matches_hf_generate (tiny model, 32 new tokens, do_sample=False),
  test_eos_stops, test_seeded_sampling_reproducible.
test_weights_io.py: test_roundtrip_exact, test_tied_file_has_no_lm_head, test_untied_has_lm_head.
GPU test (@gpu): test_fp16_autocast_forward_backward_100m (micro-batch 2, no NaN/inf in loss/grads).

DEFINITION OF DONE
All non-gpu tests pass on CPU in CI time (<3 min excluding @slow); print_model_summary.py prints
per-module params and totals for any config; nothing outside Phase 3 implemented.
```

**Agent tier**
STRONG. RoPE convention, tie semantics and numerical parity are subtle, and a silent error here poisons every later phase.

**Review prompt**
```
Numerically audit EdgeLM-100M Phase 3. Confirm: RoPE uses HF rotate_half with the same inv_freq
and position indexing; RMSNorm casts like HF (weight multiply after cast back); GQA repeat_kv maps
query head h to kv head h // (n_heads/n_kv_heads) exactly as HF; residual init scaling applied
only to o_proj/down_proj; tie implemented by parameter sharing (not copying); parity tests compare
logits not just loss and cover T=1. Try breaking parity deliberately (e.g. swap rotate_half for
interleaved) and confirm a test fails.
```

**Acceptance criteria**
- **P3-AC1:** Analytic parameter count equals the counted count for every config. The values are 100,687,104 (100M tied), 106,978,560 (100M untied) and 12,587,904 (pilot).
- **P3-AC2:** FP32 CPU logits parity with HF has max |Δ| ≤ 1e-4 for all four tiny variants and all three sequence lengths. The `@slow` 100M case also passes.
- **P3-AC3:** Our state_dict loads into HF with `strict=True`, and HF's state_dict loads into ours.
- **P3-AC4:** The causality test passes.
- **P3-AC5:** Greedy `generate` matches HF `generate` token-for-token.
- **P3-AC6:** The safetensors round trip is exact, and the tied file has no `lm_head.weight`.
- **P3-AC7:** The SDPA path equals the naive path (≤ 1e-5).
- **P3-AC8 (`@gpu`, run in Phase 5):** The FP16 autocast forward and backward pass is finite.

**Tests**
Listed in the prompt.

**Metrics tracked**
- Parameter counts.
- Maximum and mean |Δlogit| against HF, logged by the parity test.

**Compute budget**
0 GPU-h, local CPU.

**Time estimate**
5 h.

**Risks and fallbacks**
- HF API drift around RoPE config or attention implementation: build HF with `attn_implementation="eager"` for parity, and pin the `transformers` version in `[dev]` once tests pass.
- SDPA falls back to the math backend for GQA shapes: explicit `repeat_kv` avoids that.

---

### Phase 4: Training engine

**Goal**
A DDP training script with FP16 autocast and GradScaler, gradient accumulation, a stateless cosine LR with warmup, clipping, W&B and JSONL logging, and atomic, Hub-synced checkpoints. A fresh Kaggle session must be able to resume it exactly, including the data position.

**Inputs / dependencies**
- Phase 1: config.
- Phase 2: shards and `meta.json`.
- Phase 3: model and weights I/O.

**Files created or modified**
- `src/edgelm/training/distributed.py`, `lr_schedule.py`, `optim.py`, `checkpoint.py`, `hub_sync.py`, `trainer.py`, `loggers.py`
- `src/edgelm/data/loader.py`
- `scripts/train.py`, `scripts/fetch_checkpoint.py`, `scripts/verify_checkpoint.py`, `scripts/preflight.py`
- `tests/test_loader.py`, `test_lr_schedule.py`, `test_checkpoint.py`, `test_ddp_cpu.py`, `test_resume_equivalence.py`, `test_grad_accum.py`, `test_overfit.py`, `test_hub_sync.py`

**Implementation steps**
1. **`setup_distributed()`.** Read the torchrun environment variables. Use NCCL on CUDA and gloo on CPU. Add `broadcast_flag()` so every rank agrees on stopping.
2. **Data stream.** Chunk i is `tokens[i·T : i·T+T+1]`.
   - Each epoch uses permutation `rng(seed + epoch)`.
   - For a global micro-step, rank r takes `micro_bs` chunks at `cursor + r·micro_bs`, and then the cursor advances by `world · micro_bs`.
   - The state is `{epoch, cursor}`, so resume is O(1).
3. **LR.** `lr_at(step)` gives linear warmup, then cosine decay to `lr_min`. Set it on the parameter groups every step. There's no scheduler object; the step counter is the scheduler state.
4. **AdamW.**
   - Two groups: weight decay on parameters with `ndim ≥ 2`, including the tied embedding, and none on norms.
   - Use `fused=True` when available on CUDA.
5. **Step.**
   - Use `no_sync()` for all micro-steps except the last.
   - `autocast(fp16)`, then `scaler.scale(loss / accum).backward()`, then `unscale_`, then clip to 1.0, then `scaler.step` and `scaler.update`.
   - Detect skipped steps by a drop in the scaler's scale, and count them.
6. **Checkpoint.**
   - Write to `ckpt/step_{N}.tmp/`, then rename to `ckpt/step_{N}/`. The `COMPLETE` marker is written last.
   - Contents:
     - `model.safetensors` (FP32)
     - `train_state.pt`: optimizer, scaler, step, tokens seen, data state, best val, W&B run id
     - `rng_rank{r}.pt`: Python, NumPy, torch CPU and CUDA RNG states
     - The resolved config
     - `meta.json`: config hash, git commit, data meta SHA-256, time
   - Keep the last 2 checkpoints locally.
7. **`HubSync`, rank 0 only.**
   - A background thread uploads `step_N/` to the private repo `ckpt/step_N/`.
   - After each upload, delete remote checkpoints except the newest 2 plus `best/`, then call `HfApi.super_squash_history` if the installed `huggingface_hub` has it. Otherwise log a warning about storage growth.
   - `wait()` before exit.
   - `download_latest()` picks the highest complete step.
8. **Resume (`--resume auto`).**
   - Use the newest complete local checkpoint. Otherwise download from the Hub. Otherwise start fresh.
   - A config-hash mismatch is a hard error unless `--allow-config-change` is given, and that is logged.
9. **Graceful stop.**
   - Rank 0 checks elapsed time against `max_session_hours`, and the SIGTERM flag, on every optimizer step and broadcasts the result.
   - All ranks stop at the same step. Save, join the upload, then exit 0.
10. **Logging.**
    - Write W&B on rank 0, resuming with `id` and `resume="allow"`.
    - Mirror every metric to `metrics.jsonl` in the checkpoint directory. This file is the source of truth, and it works offline.
11. **Eval.** Every `eval_every` steps, compute val loss over `eval_batches` fixed val chunks (the first N chunks, unpermuted), reduced across ranks.
12. **Scripts.**
    - `fetch_checkpoint.py`: Hub to local.
    - `verify_checkpoint.py`: load on CPU, check `COMPLETE`, step and hash.
    - `preflight.py`: print the resume step, tokens seen, steps remaining, and the stop step for this session at the last measured tokens/s.

**Coding-agent prompt**
```
CONTEXT
EdgeLM-100M trains on Kaggle 2xT4 with `torchrun --standalone --nproc_per_node=2 scripts/train.py`
launched from a notebook cell. T4: FP16 autocast + torch.amp.GradScaler (no BF16). Sessions can die
without warning and hard-stop at ~12 h; ~30 GPU-h/week total. Resume across sessions must restore
model, optimizer, scaler, LR step, all RNG states, and the exact data position. Package src/edgelm/:
config (edgelm.utils.config: load_config, config_hash; TrainConfig fields: seed, micro_batch_size,
grad_accum_steps, total_tokens, lr_peak, lr_min, warmup_steps, weight_decay, beta1, beta2, eps,
grad_clip, amp_dtype, compile, eval_every, eval_batches, ckpt_every, keep_local_ckpts, ckpt_dir,
hub_repo_id, max_session_hours), model (edgelm.model.transformer.EdgeLMForCausalLM; forward returns
(logits, loss)), weights I/O (edgelm.model.weights_io), shards (edgelm.data.shards.open_shard,
read_meta: uint16 memmaps train.bin/val.bin, meta.json).

SCOPE (Phase 4 only): distributed setup, data stream, LR, optimizer, train loop, eval loop,
checkpoint save/load, Hub sync, logging, CLI scripts, CPU tests. Do NOT modify model math; do NOT
add custom CUDA/Triton kernels; torch.compile only behind train.compile (default false).

FILES
src/edgelm/training/{distributed.py, lr_schedule.py, optim.py, checkpoint.py, hub_sync.py,
trainer.py, loggers.py}; src/edgelm/data/loader.py; scripts/{train.py, fetch_checkpoint.py,
verify_checkpoint.py, preflight.py}; tests/{test_loader.py, test_lr_schedule.py, test_checkpoint.py,
test_ddp_cpu.py, test_resume_equivalence.py, test_grad_accum.py, test_overfit.py, test_hub_sync.py}

INTERFACES
distributed.py: @dataclass DistInfo(rank, local_rank, world_size, device, is_main);
  setup_distributed() -> DistInfo (env from torchrun; nccl if cuda else gloo; single-process if no
  env); cleanup(); broadcast_flag(flag:bool, dist:DistInfo) -> bool (rank-0 value to all);
  all_reduce_mean(x:float, dist) -> float.
loader.py: class PackedDataStream: __init__(tokens:np.memmap, seq_len:int, micro_batch_size:int,
  rank:int, world_size:int, seed:int); n_chunks = (len(tokens)-1)//seq_len; per-epoch permutation
  np.random.default_rng(seed+epoch).permutation(n_chunks) (drop remainder that doesn't fill a full
  world*micro block); next_batch() -> (x:LongTensor[B,T], y:LongTensor[B,T]) where chunk i gives
  x=tokens[i*T:i*T+T], y=tokens[i*T+1:i*T+T+1]; state_dict() -> {"epoch":int,"cursor":int};
  load_state_dict(d); property epoch_float. Also def fixed_eval_batches(tokens, seq_len, batch,
  n_batches, rank, world) -> list of (x,y) (first chunks, no permutation, rank-strided).
lr_schedule.py: lr_at(step:int, warmup_steps:int, total_steps:int, lr_peak:float, lr_min:float)
  -> float (linear warmup from lr_peak/warmup at step 0 to lr_peak at warmup; cosine to lr_min at
  total_steps; constant lr_min after).
optim.py: build_optimizer(model, cfg:TrainConfig, device) -> torch.optim.AdamW (decay group:
  params with ndim>=2; no-decay group: ndim<2; dedupe tied params; fused=True if cuda and supported).
checkpoint.py: @dataclass TrainState(step:int, tokens_seen:int, best_val:float|None,
  wandb_run_id:str|None, skipped_steps:int); save_checkpoint(root:Path, step:int, model, optimizer,
  scaler, state:TrainState, data_state:dict, cfg, dist) -> Path (all ranks write their rng file;
  rank 0 writes the rest into step_{N}.tmp then rename; barrier; COMPLETE marker last; prune to
  keep_local_ckpts); load_checkpoint(path, model, optimizer, scaler, dist) -> (TrainState,
  data_state) (restore rng for this rank; map_location cpu then move); find_latest_complete(root)
  -> Path|None; checkpoint meta includes config_hash, git commit (if available), data meta sha256.
hub_sync.py: class HubSync(repo_id:str, token:str|None, keep:int=2): submit(path:Path) (non-blocking,
  one background thread, queue size 1 - newer submit replaces pending), wait(timeout=None),
  download_latest(dest:Path) -> Path|None; after each upload delete older remote step_* folders
  beyond `keep` (keep "best/") and call HfApi.super_squash_history if available (feature-detect;
  warn otherwise). Repo created private if missing. All network calls via an injectable HfApi
  so tests can mock it.
loggers.py: class MetricLogger(jsonl_path, wandb_cfg, is_main, resume_id) with log(dict, step),
  finish(); W&B optional (log.wandb_enabled or env WANDB_MODE=disabled); returns run id.
trainer.py: class Trainer(cfg, dist, resume:str, allow_config_change:bool=False,
  overfit_one_batch:bool=False); train() -> dict summary. Steps: tokens_per_step = micro*accum*
  world*seq_len; total_steps = total_tokens // tokens_per_step; model -> DDP(device_ids=[local_rank])
  on cuda; micro-steps use model.no_sync() except last; autocast(device_type, dtype=float16,
  enabled=amp_dtype=="fp16"); GradScaler enabled only when fp16 on cuda; unscale_ -> clip_grad_norm_
  (log pre-clip norm) -> scaler.step -> scaler.update; skipped step = scale decreased; set lr per
  step from lr_at. Log every log_every: loss, lr, grad_norm, loss_scale, skipped_steps, tokens_seen,
  tok_per_s (global), step_time_s, mfu (= tok/s * flops_per_token / (world*65e12), flops_per_token
  = 6*N_params + 12*L*d*T), max_mem_gb, epoch. Eval every eval_every: val_loss (all-reduced), track
  best_val (save best/ pointer = copy of step dir name in train_state). Checkpoint every ckpt_every
  and at stop. Stop conditions (decided on rank 0, broadcast every step): step==total_steps,
  elapsed >= max_session_hours, SIGTERM/SIGINT flag. On stop: save, hub.wait(), finish logger.
  overfit_one_batch: reuse the first batch forever, no eval/ckpt.
scripts/train.py: argparse --config, --override (repeatable), --resume {auto,none,<path>},
  --max-session-hours (overrides config), --data-dir, --ckpt-dir, --allow-config-change,
  --overfit-one-batch, --no-wandb. Prints config hash and resume info on rank 0.
scripts/fetch_checkpoint.py --repo-id --dest ; verify_checkpoint.py --path|--repo-id
  [--expect-step-ge N] ; preflight.py --config --ckpt-dir --data-dir [--tok-per-s X] prints
  resume step, tokens seen, remaining steps, projected stop step for this session.

CONSTRAINTS: no in-notebook multiprocessing; rank-0-only filesystem writes except per-rank rng files;
never let ranks diverge on step count (always broadcast stop); HF token from env HF_TOKEN; no
network in tests (mock HfApi); CPU tests use gloo + torch.multiprocessing.spawn inside pytest
(world_size 2) with amp fp32.

TESTS
test_loader.py: test_epoch_no_repeats_across_ranks, test_epoch_covers_all_full_blocks,
  test_state_roundtrip_continues_identically, test_epoch_rollover_new_permutation, test_xy_shift.
test_lr_schedule.py: test_warmup_endpoints, test_cosine_midpoint, test_end_equals_lr_min,
  test_monotone_after_warmup.
test_checkpoint.py: test_atomic_save_ignores_tmp (exception before COMPLETE -> previous remains
  latest), test_prune_keeps_n, test_config_hash_mismatch_raises, test_rng_restored.
test_ddp_cpu.py: test_two_rank_params_identical_after_steps (checksum per step, 20 steps).
test_resume_equivalence.py: run A 12 steps; run B 6 steps -> save -> NEW process group -> resume ->
  6 steps; world_size 2, grad_accum 3, tiny model, fp32 CPU, torch.use_deterministic_algorithms(True);
  assert torch.equal on all params and optimizer state, identical loss lists, identical data state.
test_grad_accum.py: accum 4 x micro 2 equals accum 1 x micro 8 (max abs diff <= 1e-6, fp32).
test_overfit.py: tiny model, overfit_one_batch, loss < 0.05 within 300 steps (CPU).
test_hub_sync.py: mocked HfApi records upload_folder/delete calls; keep=2 pruning; download_latest
  picks highest COMPLETE step; wait() joins.

DEFINITION OF DONE
All CPU tests pass in CI (<5 min); `torchrun --standalone --nproc_per_node=2 scripts/train.py
--config configs/pilot_10m.yaml --override train.total_tokens=262144 ... ` runs on CPU with gloo
against a tiny synthetic shard (provide a tests/fixtures generator) and resumes; nothing outside
Phase 4 implemented.
```

**Agent tier**
STRONG. DDP, AMP and resume bugs are silent and expensive, and they only show up hours into a GPU run.

**Review prompt**
```
Audit EdgeLM-100M Phase 4 for silent-failure bugs: (1) any rank-divergent control flow that could
deadlock NCCL (stop decisions, eval, checkpoint barriers); (2) GradScaler order (unscale before clip,
clip uses unscaled grads, skipped-step detection); (3) no_sync usage and loss/accum scaling;
(4) LR derived from optimizer step not micro-step; (5) data cursor saved AFTER the batches of the
saved step were consumed (off-by-one = repeated or skipped data); (6) RNG restored per rank;
(7) Hub sync never blocks training and wait() is called before exit; (8) checkpoint atomicity.
Read test_resume_equivalence carefully - confirm it truly uses a fresh process group.
```

**Acceptance criteria**
- **P4-AC1:** Two-rank gloo DDP keeps parameters identical across ranks at every step.
- **P4-AC2:** Resume equivalence is bit-exact on CPU, including grad accumulation 3 and world size 2.
- **P4-AC3:** The loader has no repeats within an epoch, full coverage, and a state round trip that continues identically.
- **P4-AC4:** LR endpoints and monotonicity hold.
- **P4-AC5:** Grad-accumulation equivalence holds to ≤ 1e-6.
- **P4-AC6:** Checkpoints are atomic, and incomplete directories are never selected.
- **P4-AC7:** A graceful stop happens at the same step on all ranks, the upload is joined, and the exit code is 0.
- **P4-AC8:** A config-hash mismatch on resume is a hard error.
- **P4-AC9:** CPU overfit-one-batch reaches loss < 0.05 within 300 steps.
- **P4-AC10:** Every required metric key is present in `metrics.jsonl`.

**Tests**
Listed in the prompt.

**Metrics tracked**
- Logged by this phase: loss, val_loss, lr, grad_norm, loss_scale, skipped_steps, tokens_seen, tok_per_s, step_time_s, mfu, max_mem_gb, epoch.
- Checked here: their presence and schema.

**Compute budget**
0 GPU-h. All tests run on CPU. The first GPU contact is Phase 5.

**Time estimate**
7 h.

**Risks and fallbacks**
- NCCL hangs at init on Kaggle: set `NCCL_P2P_DISABLE=1` (playbook).
- `fused` AdamW is unavailable: fall back to the foreach implementation.
- `super_squash_history` is missing: prune folders and accept history growth. Delete the private repo after release.
- `torch.compile` breaks with DDP: leave `compile: false`. It's optional.

---

### Phase 5: Pilot training

**Goal**
Prove the full GPU path on Kaggle with the 12.6M pilot: FP16, NCCL, checkpoints, Hub sync and kill/resume. Then measure 100M throughput and memory, which set the micro-batch size and the full-run token budget.

**Inputs / dependencies**
- Phases 2–4.
- The Kaggle Dataset `edgelm-tinystories-v1`.
- The HF token and W&B key in Kaggle Secrets.

**Files created or modified**
- `configs/pilot_10m.yaml` (tuned)
- `configs/edgelm_100m.yaml` (micro-batch, grad accumulation and compile set from measurements)
- `benchmarks/throughput_sweep.py`
- `notebooks/kaggle/01_pilot.ipynb`
- `benchmarks/results/throughput_t4x2.json`
- `experiments/scaling/pilot_report.md`
- `tests/test_throughput_sweep.py`

**Implementation steps**
1. Run the notebook interactively for the first ~20 minutes (playbook cells 1–6): environment check, data verification and secrets.
2. **GPU overfit test.** Run `--overfit-one-batch` on the pilot config with FP16, up to 300 steps. Also run the `@gpu` pytest tests.
3. **Throughput sweep on the 100M config.**
   - `micro_bs ∈ {8, 16, 32, 64}`, with grad accumulation adjusted to keep 262,144 tokens per step.
   - `compile ∈ {off, on}`.
   - `world ∈ {1, 2}`.
   - 10 warmup steps, then 20 timed steps per point.
   - Record tokens/s, step time, peak memory, MFU and the SDPA backend actually used.
   - OOM points are recorded as OOM.
4. **Pilot run.**
   - Run as a commit run: 200M tokens, 3,051 steps at 65,536 tokens per step.
   - Checkpoint every 500 steps to the private Hub repo `edgelm-pilot-ckpt`.
5. **Kill test.**
   - Around step 1,000, kill `torchrun` (interrupt the cell). Relaunch with `--resume auto`.
   - Check: same W&B run id, step and LR continuity, and data cursor.
6. **100M smoke test.** Run 100 steps on the chosen 100M configuration. Check:
   - No NaN.
   - Loss decreasing.
   - Measured time to save and upload one 1.21 GB checkpoint.
7. Generate 10 samples from the pilot at fixed seeds (greedy and T = 0.8).
8. Write `pilot_report.md` and commit the chosen `micro_bs`, `grad_accum` and `compile` to `edgelm_100m.yaml`.

**Coding-agent prompt**
```
CONTEXT
EdgeLM-100M Phases 1-4 are done: model (edgelm.model.transformer.EdgeLMForCausalLM), configs
(edgelm.utils.config.load_config with dotted overrides), trainer (scripts/train.py via torchrun,
--override, --resume, --overfit-one-batch, --max-session-hours), data shards on Kaggle at
/kaggle/input/edgelm-tinystories-v1. Hardware: Kaggle 2xT4, FP16 autocast + GradScaler, SDPA only.

SCOPE (Phase 5 only): a throughput sweep script, the pilot Kaggle notebook, a report template.
Do NOT change model math or trainer logic (bug fixes found here go in a separate, reviewed PR).

FILES
benchmarks/throughput_sweep.py; notebooks/kaggle/01_pilot.ipynb;
experiments/scaling/pilot_report.md (template with [TO MEASURE] fields); tests/test_throughput_sweep.py

INTERFACES
benchmarks/throughput_sweep.py: launched via torchrun (world 1 or 2). CLI: --config,
  --micro-bs 8,16,32,64, --compile off,on, --tokens-per-step 262144, --warmup-steps 10,
  --timed-steps 20, --out benchmarks/results/throughput_t4x2.json (append/merge by key).
  For each (micro_bs, compile): build model+optimizer fresh, synthetic random tokens (no data
  dependency), grad_accum = tokens_per_step // (micro_bs*seq_len*world); run warmup then timed
  steps with torch.cuda.synchronize(); record tok_per_s, step_time_s (mean, p50, p90),
  max_mem_allocated_gb, max_mem_reserved_gb, mfu (flops_per_token = 6*N + 12*L*d*T, peak 65e12 per
  GPU), sdpa_backend (detect by attempting each backend with torch.nn.attention.sdpa_kernel inside
  a try and recording which succeeds for our shapes; if API missing, record "unknown"), torch
  version, GPU name, world size; catch OOM -> record {"status":"oom"} and continue (empty cache).
  Helper flops_per_token(cfg) in the same file, unit-tested.
notebooks/kaggle/01_pilot.ipynb cells: (1) check_env; (2) secrets -> env; (3) clone repo at tag,
  pip install -e . --no-deps; (4) verify_shards; (5) pytest -m gpu -q; (6) overfit-one-batch pilot
  (torchrun, 300 steps); (7) throughput sweep world=1 then world=2 for configs/edgelm_100m.yaml;
  (8) pilot run torchrun ... --config configs/pilot_10m.yaml --resume auto
  --override train.hub_repo_id=<user>/edgelm-pilot-ckpt; (9) markdown instructions for the
  kill/resume test (interrupt cell 8 at ~step 1000, re-run cell 8); (10) 100M smoke:
  --override train.total_tokens=26214400 train.ckpt_every=100 (100 steps), time checkpoint upload;
  (11) sample generation with edgelm.inference.generate from the latest pilot checkpoint, seeds
  0..4, greedy and T=0.8 top_k=40; prints and saves samples to /kaggle/working/pilot_samples.json.
  Do not import torch with CUDA in the notebook kernel before torchrun cells (use subprocess cells).

TESTS
tests/test_throughput_sweep.py: test_flops_per_token_100m (== 6*100_687_104 + 12*15*768*512),
  test_grad_accum_derivation, test_result_merge_by_key (pure-python parts; no GPU).

DEFINITION OF DONE
Notebook runs top-to-bottom on Kaggle T4x2; sweep JSON produced; report template lists every
measurement needed by acceptance criteria P5-AC1..AC6; nothing outside Phase 5 implemented.
```

**Agent tier**
CHEAP. The code is a benchmark script and a notebook. A STRONG reviewer and a human interpret the results.

**Review prompt**
```
Review EdgeLM-100M pilot results (pilot_report.md, throughput_t4x2.json, W&B pilot run).
Check: initial loss ~= ln(8192)=9.01; loss_scale stable and skipped steps rare after warmup;
resume continuity (step, lr, loss within noise, same run id, data cursor); throughput scaling 1->2
GPUs; chosen micro_bs leaves >=1.5 GB headroom; SDPA backend is efficient not math; checkpoint
upload time acceptable vs ckpt_every. Flag anything that would endanger an 18 h run. Recommend
micro_bs/compile with justification from the numbers.
```

**Acceptance criteria**
- **P5-AC1:**
  - GPU overfit-one-batch reaches loss < 0.1 within 300 steps with FP16 and GradScaler.
  - At most 1% of steps are skipped after the first 50.
  - The `@gpu` tests pass.
- **P5-AC2:** For the pilot:
  - Step-0 loss is within ±0.3 of 9.01.
  - Final val loss is below the train unigram entropy from Phase 2.
  - No loss spike exceeds the EMA by more than 0.5 nats.
  - Most of the 10 samples read as English sentences (human check).
- **P5-AC3:** After the kill and resume:
  - Training restarts from the last complete checkpoint step.
  - The first post-resume loss is within ±0.05 of the pre-kill EMA.
  - The LR equals `lr_at(step)`.
  - The W&B run id is unchanged and the data cursor matches.
- **P5-AC4:** `throughput_t4x2.json` covers every sweep point, and the chosen configuration's peak reserved memory is at most 13.5 GB.
- **P5-AC5:** The 100M smoke test is finite and its loss decreases. Checkpoint upload time is measured.
- **P5-AC6:** At most 3.0 GPU-h are used.

**Tests**
`test_throughput_sweep.py`, as listed above.

**Metrics tracked**
- Tokens/s, MFU, memory and SDPA backend.
- Pilot loss and val loss curves.
- Loss scale and skipped steps.
- Checkpoint save and upload seconds.

All of these are `[TO MEASURE]`.

**Compute budget: 3.0 GPU-h on Kaggle T4 ×2**

| Item | GPU-h |
|---|---|
| Setup and tests | 0.25 |
| Overfit test | 0.1 |
| Sweep (about 16 points at about 2–3 min each) | 0.75 |
| Pilot run: 200M tokens at 100K–200K tokens/s `[ESTIMATE]` (17–33 min), plus eval, kill and resume | 0.9 |
| 100M smoke test | 0.35 |
| Buffer | 0.65 |

**Time estimate**
4 h active.

**Risks and fallbacks**
- Throughput below 17K tokens/s: one epoch then becomes the full run, which is still above the brief's 300M tokens. Document this.
- A `compile` failure: use eager mode.
- The 100M model OOMs at `micro_bs` 32: use 16 with grad accumulation 16.
- An NCCL hang: set `NCCL_P2P_DISABLE=1`.

---

### Phase 6: Architecture ablations

**Goal**
Answer the two architecture questions that change the 100M config, GQA vs MHA and tied vs untied, with matched-compute proxy runs. Add a short 100M LR-stability probe, because the full run is a one-shot.

**Why these choices, given 4 GPU-hours**
- **GQA vs MHA at matched parameters (17.3M proxy).** This directly decides between L15/GQA and L13/MHA at 100M.
  - The parameter counts match within 768 (17,308,800 vs 17,308,032).
  - FLOPs per token are within 2%: 125.1M vs 122.7M.
- **Tied vs untied.** This decides the parameter budget and the GGUF size.
  - FLOPs per token are identical, because the LM-head matmul runs either way. Only the parameter count differs.
  - Caveat: the embedding share is 18% at proxy scale but 6.2% at 100M, so the proxy exaggerates the effect.
- **100M LR probe.** A divergent 18 h run is the most expensive possible failure. This is the cheapest insurance.
- **Context length is not ablated.** It's decided from the measured story-length distribution: keep 512 if p95 ≤ 512 tokens `[TO MEASURE]`. A 256-vs-512 proxy run is an optional stretch if at least 45 minutes remain.

**Inputs / dependencies**
- Phase 5: measured proxy-scale throughput (estimated from the pilot), a verified trainer, and the pilot LR (1e-3) confirmed stable.

**Files created or modified**
- `configs/ablation_proxy_gqa.yaml`, `ablation_proxy_mha.yaml`, `ablation_proxy_untied.yaml`, `ablation_lrprobe_100m.yaml`
- `notebooks/kaggle/02_ablations.ipynb`
- `experiments/ablations/analyze.py`, `experiments/ablations/README.md`
- `benchmarks/results/ablations.json`
- `docs/ablation_report.md`
- `tests/test_ablation_configs.py`

**Implementation steps**
1. **Proxy configs.**
   - d 384, H 6, ffn 1024, ctx 512.
   - GQA: L 9, KV 2. MHA: L 8, KV 6. Untied: GQA with `tie: false` (20,454,528 parameters).
   - Training: seed 1234 (same data order), 150M tokens at 131,072 tokens per step (1,144 steps), LR 1e-3 to 1e-4, warmup 100, eval every 50 steps.
2. **LR probe config.**
   - The 100M configuration, warmup 30, `total_tokens` = 100 steps × 262,144.
   - Run three times with `--override train.lr_peak` at 3e-4, 6e-4 and 1.2e-3.
   - The probe's cosine schedule is only 100 steps long, so it tests early-training stability, not final quality. State this caveat in the report.
3. Run all six runs sequentially in one or two commit sessions. Each run gets its own W&B run and checkpoint directory. Proxy runs don't need Hub sync.
4. **`analyze.py`.**
   - Reads `metrics.jsonl` files.
   - Plots val loss against tokens and against wall-clock time.
   - Computes the final val loss as the mean of the last 3 evals.
   - Applies the pre-registered decision rules and writes `ablations.json` and the report tables.
5. **Pre-registered decision rules, on val only**
   - Keep GQA (L15, KV4) unless MHA wins by more than 0.02 nats; if it does, switch to MHA L13 (98,324,736 parameters).
   - Keep tied embeddings unless untied wins by more than 0.03 nats.
   - For LR:
     - Use 6e-4 unless it shows instability: a spike more than 0.5 nats above the EMA, a loss scale below 1, or a grad norm above 10× its median.
     - If 6e-4 is unstable, use 3e-4.
     - Use 1e-3 only if 1.2e-3 is stable *and* beats 6e-4 by more than 0.05 at probe end.
   - There are no seed replicates. Differences inside the thresholds are reported as "no detectable difference".
6. Update `edgelm_100m.yaml` with the decisions and log them in `decisions.md`.

**Coding-agent prompt**
```
CONTEXT
EdgeLM-100M (Llama-style LM, Kaggle 2xT4). Trainer (scripts/train.py via torchrun) writes
metrics.jsonl per run (keys: step, tokens_seen, loss, val_loss, lr, grad_norm, loss_scale,
skipped_steps, tok_per_s, ...). Param counting: edgelm.model.param_count.analytic_param_count.

SCOPE (Phase 6 only): ablation configs, a Kaggle notebook to run them, an analysis script, report.
Do NOT modify model/trainer code.

FILES
configs/ablation_proxy_gqa.yaml (d384 L9 H6 KV2 ffn1024 ctx512 tied),
configs/ablation_proxy_mha.yaml (d384 L8 H6 KV6 ffn1024 tied),
configs/ablation_proxy_untied.yaml (as gqa, tie false),
  all three: vocab 8192, seed 1234, micro 64, accum 2 (= 131,072 tokens/step at world 2),
  total_tokens 150_000_000, lr_peak 1e-3, lr_min 1e-4, warmup 100, eval_every 50,
  eval_batches 16, ckpt_every 400, hub_repo_id null.
configs/ablation_lrprobe_100m.yaml: copy of edgelm_100m.yaml with warmup 30,
  total_tokens 26_214_400 (100 steps at 262,144), eval_every 25, ckpt_every 1000, hub null.
notebooks/kaggle/02_ablations.ipynb: setup cells (env, secrets, clone, verify data) then one cell per
  run: torchrun --standalone --nproc_per_node=2 scripts/train.py --config <cfg> --resume auto
  --ckpt-dir /kaggle/working/abl/<name> ; LR probe cells use --override train.lr_peak=<v> with names
  lr3e-4, lr6e-4, lr1.2e-3; final cell zips metrics.jsonl files to /kaggle/working/abl_metrics.zip.
experiments/ablations/analyze.py: CLI --runs-dir --out-json benchmarks/results/ablations.json
  --out-md docs/ablation_report.md --plots-dir experiments/ablations/plots. Computes per run:
  params (analytic), flops_per_token, final_val (mean of last 3 val evals), tokens, wall-clock,
  mean tok/s, max spike over EMA(0.98) of train loss, min loss_scale, grad_norm p50/max.
  Applies decision rules: GQA kept unless mha.final_val < gqa.final_val - 0.02; tied kept unless
  untied.final_val < gqa.final_val - 0.03; LR rule: default 6e-4; unstable(run) = max_spike > 0.5
  or min_loss_scale < 1 or max_grad_norm > 10*p50; if unstable(6e-4) -> 3e-4; elif not unstable(1.2e-3)
  and loss(1.2e-3) < loss(6e-4) - 0.05 -> 1e-3. Writes decisions + all numbers to JSON; writes a
  markdown report with tables and plots (val loss vs tokens, vs wall-clock); every number in the
  markdown comes from the JSON.
experiments/ablations/README.md: how to reproduce.
tests/test_ablation_configs.py: test_proxy_params (gqa 17,308,800; mha 17,308,032; untied 20,454,528),
  test_matched_params_within_0_01_percent, test_decision_rules (synthetic metrics -> expected
  decisions, including tie cases), test_report_numbers_from_json.

DEFINITION OF DONE
Configs load; tests pass; analyze.py runs on synthetic metrics fixtures and produces JSON+MD+plots;
nothing outside Phase 6 implemented.
```

**Agent tier**
CHEAP. These are configs and an analysis script. The decision rules are already fixed.

**Review prompt**
```
Review EdgeLM-100M ablation results. Verify the runs used identical data order and token budgets,
that GQA/MHA were param-matched, that decisions follow the pre-registered rules exactly (no
post-hoc threshold changes), and that the report states the limitations (single seed, proxy scale,
embedding share 18% vs 6%). Check the LR probe for early instability signals. State the final
100M config and whether any result is within noise.
```

**Acceptance criteria**
- **P6-AC1:** All six runs complete, or failures are documented, within 4.0 GPU-h.
- **P6-AC2:** The GQA and MHA parameter counts match within 0.01%, and the token budgets are identical.
- **P6-AC3:** `ablations.json` contains every metric and the three decisions, and `docs/ablation_report.md` is rendered only from that JSON.
- **P6-AC4:** The final `edgelm_100m.yaml` reflects the decisions, and `decisions.md` has an entry for each.
- **P6-AC5:** No test-set data is used anywhere.

**Tests**
`test_ablation_configs.py`, as listed above.

**Metrics tracked**
- Final val loss.
- Loss against tokens and against wall-clock time.
- Tokens/s.
- Loss scale, spikes and grad norm.

All of these are `[TO MEASURE]`.

**Compute budget: ≤ 4.0 GPU-h on Kaggle T4 ×2**

| Item | GPU-h |
|---|---|
| Three proxy runs at about 17–35 min each `[ESTIMATE]`, from 72K–144K tokens/s at about 125 MFLOP/token | 1.0–1.75 |
| Three LR probes at about 9–22 min each `[ESTIMATE]` | 0.5–1.1 |
| Setup and overhead | 0.4 |
| Optional context-length stretch run | Up to 0.5 |

Unused hours go to contingency.

**Time estimate**
3 h active.

**Risks and fallbacks**
- The proxy runs are slower than estimated: cut proxy tokens to 100M for *all* runs, so they stay equal.
- The LR probe is inconclusive: use 6e-4, a well-established value for this scale.
- A session dies mid-ablation: rerun only the failed run.

---

### Phase 7: Full pretraining

**Goal**
Train the final 100M model for the measured token budget, across about two Kaggle sessions with verified resumption. The result is a complete, Hub-backed final checkpoint and a clean training log.

**Inputs / dependencies**
- Phase 5: throughput, micro-batch size and compile setting.
- Phase 6: architecture and LR decisions.
- Phase 4: engine.

**Files created or modified**
- `configs/edgelm_100m.yaml` (frozen)
- `scripts/compute_token_budget.py`
- `notebooks/kaggle/03_pretrain.ipynb`
- `docs/training_log.md`
- `benchmarks/results/pretrain_summary.json`
- `tests/test_token_budget.py`

**Implementation steps**
1. **Token budget.** Compute `total_tokens = min(4 × train_tokens, floor(0.85 × measured_tok_s × 16.5 h × 3600))`, rounded down to whole steps, and log the epoch count.
   - Expected: 2–3 epochs, about 1.0–1.5B tokens, 3,800–5,700 steps at 262,144 tokens per step `[ESTIMATE]`.
2. **Freeze the config.** Tag the repo `pretrain-v1`. Record the config hash in `training_log.md`. Create the private Hub repo `edgelm-100m-ckpt`.
3. **Session A.** A commit run of the playbook with a fresh start and `--max-session-hours 8.6`. After 10 minutes, check W&B for:
   - Loss at step 0 ≈ 9.01.
   - Throughput within 10% of the pilot measurement.
4. **Between sessions.**
   - Run `verify_checkpoint.py` against the Hub.
   - Review the curves.
   - Fill in `training_log.md`: session, start and end step, tokens, incidents and GPU-h used.
5. **Session B.** Run with `--resume auto`. After the first log interval, check:
   - Step, LR and data continuity.
   - Same run id.
   - Loss within ±0.05 of the pre-stop EMA.
   - If any check fails, **stop immediately** to save quota and debug on CPU.
6. **Kill criteria during the run**
   - **A spike more than 0.5 nats above the EMA that doesn't recover within 100 steps:** roll back to the previous checkpoint, and resume with `train.lr_peak × 0.7` via `--allow-config-change`. This is a logged deviation.
   - **A loss scale below 1, or persistent NaN:** stop and debug.
   - **Val loss rising across an epoch boundary:** finish that epoch and use the best-val checkpoint.
7. **If a session dies:** resume from the last checkpoint. The lost time comes out of contingency, at most about 0.5 h per incident.
8. **Final cell.**
   - Verify the final checkpoint.
   - Compute val loss on the full val set.
   - Generate 10 samples.
   - Write `pretrain_summary.json` with tokens, steps, epochs, GPU-h, mean tokens/s, final and best val loss, skipped steps and incidents.

**Coding-agent prompt**
```
CONTEXT
EdgeLM-100M: final 100M pretraining on Kaggle 2xT4 across ~2 sessions (<=8.6 h training each,
hard cap 12 h). Trainer: scripts/train.py via torchrun with --resume auto, --max-session-hours,
Hub sync to a private repo (train.hub_repo_id). Measured throughput is in
benchmarks/results/throughput_t4x2.json (Phase 5). Data meta (train token count) in
/kaggle/input/edgelm-tinystories-v1/meta.json.

SCOPE (Phase 7 only): token-budget script, pretrain notebook, training-log template, summary
writer. Do NOT change model or trainer code.

FILES
scripts/compute_token_budget.py: CLI --throughput-json --config configs/edgelm_100m.yaml
  --data-meta <meta.json> --effective-hours 16.5 --safety 0.85 --max-epochs 4 [--write].
  Picks the tok_per_s entry matching the config's micro_bs/compile/world=2; tokens_per_step =
  micro*accum*2*seq_len; budget = min(max_epochs*train_tokens, floor(safety*tok_s*hours*3600));
  total_tokens = (budget // tokens_per_step) * tokens_per_step; prints steps, epochs, ETA per session;
  with --write updates train.total_tokens in the YAML (preserve comments/order using a
  minimal line edit, not a YAML re-dump) and prints the new config hash.
notebooks/kaggle/03_pretrain.ipynb: playbook cells (env check, secrets, clone at tag pretrain-v1,
  pip -e --no-deps, verify_shards, fetch_checkpoint, preflight, torchrun launch with
  --resume auto --max-session-hours 8.6 piped through tee to /kaggle/working/logs/,
  verify_checkpoint --expect-step-ge, final-session-only cell: full val loss + 10 samples +
  write pretrain_summary.json). Include a markdown cell with the continuity checklist and kill
  criteria from the roadmap.
scripts/summarize_pretrain.py: reads metrics.jsonl (+ training_log.md GPU-h table) ->
  benchmarks/results/pretrain_summary.json {tokens, steps, epochs, gpu_hours, mean_tok_s,
  final_val_loss, best_val_loss, best_step, skipped_steps, n_resumes, incidents[]}.
docs/training_log.md: template table: session | start UTC | end UTC | start step | end step |
  tokens | GPU-h | incidents.
tests/test_token_budget.py: test_budget_capped_by_epochs, test_budget_capped_by_time,
  test_rounds_to_whole_steps, test_yaml_line_edit_preserves_other_lines,
  test_summary_from_fixture_metrics.

DEFINITION OF DONE
Scripts tested on fixtures; notebook cells match docs/kaggle_playbook (Section 6 of roadmap);
nothing outside Phase 7 implemented.
```

**Agent tier**
STRONG. The code is small, but this phase finalizes numbers and handles incident debugging, where a wrong call wastes 9 GPU-hours.

**Review prompt**
```
Before Session A: audit the frozen edgelm_100m.yaml against Phase 5/6 outputs (micro_bs, accum,
tokens/step = 262,144, lr, warmup, total_tokens math, ckpt_every vs measured upload time, max
session hours vs 12 h cap). After each session: inspect W&B/metrics.jsonl for resume
discontinuities, loss-scale collapse, grad-norm drift, throughput regressions, epoch-boundary
val behaviour. Give a go/no-go for the next session with reasons.
```

**Acceptance criteria**
- **P7-AC1:** Training reaches `total_steps` (or the documented early stop at an epoch boundary), and the final checkpoint is `COMPLETE` on the Hub with `verify_checkpoint` passing.
- **P7-AC2:** Every resume passes the continuity checks: step, LR, data cursor, run id, and loss within ±0.05 of the EMA.
- **P7-AC3:** No spikes remain unrecovered, and fewer than 0.5% of steps after warmup are skipped.
- **P7-AC4:** Final val loss is below the val loss at the end of epoch 1, or the early-stop rule was applied and documented.
- **P7-AC5:** GPU-h used are at most 18 plus any documented contingency. `training_log.md` is complete.
- **P7-AC6:** `pretrain_summary.json` exists, with every field measured.

**Tests**
`test_token_budget.py`, as listed above.

**Metrics tracked**
- Everything Phase 4 logs, plus per-epoch val loss.
- Final and best val loss.
- GPU-h.
- Incidents.

**Compute budget: 18.0 GPU-h on Kaggle T4 ×2**
- Two sessions of about 9 h each: about 0.25 h setup, 8.6 h training including the final save and upload, and 0.15 h verification.

**Time estimate**
3 h active, plus monitoring check-ins.

**Risks and fallbacks**
- A session dies: lose at most about 30 min (one checkpoint interval). Resume and charge contingency.
- Quota is running short: end at the last checkpoint and run one short session with `--allow-config-change` to set `total_tokens` to the current step plus a 300-step cosine tail. This is a documented deviation.
- W&B outage: set `WANDB_MODE=offline`. `metrics.jsonl` remains the source of truth.

---

### Phase 8: Evaluation

**Goal**
Produce reproducible, measured quality and efficiency results for the final model on the held-out test set:
- Perplexity, bits per byte, and fixed-seed generations.
- Diversity and repetition metrics.
- A small scaling comparison.
- A written error analysis.

**Inputs / dependencies**
- Phase 7: final checkpoint.
- Phase 2: test shards, offsets and `test.txt`.
- Phase 5/6: pilot and proxy checkpoints for the scaling study.

**Files created or modified**
- `src/edgelm/evaluation/perplexity.py`, `generation_eval.py`, `diversity.py`, `efficiency.py`
- `benchmarks/prompts/story_prompts.jsonl`
- `scripts/evaluate.py`
- `notebooks/kaggle/04_eval.ipynb`
- `benchmarks/results/eval_100m.json`, `benchmarks/results/scaling.json`
- `docs/evaluation_report.md`, `docs/error_analysis.md`
- `experiments/scaling/scaling_report.md`
- `tests/test_perplexity.py`, `test_diversity.py`, `test_generation_eval.py`

**Implementation steps**
1. **"doc" protocol (primary).**
   - Each story is `[BOS] story [EOS]`. Stories longer than 512 tokens are scored with a sliding window of stride 256, scoring each token exactly once.
   - PPL = exp(Σ NLL / n_targets). EOS is included as a target; BOS is never a target.
   - BPB = Σ NLL / ln 2 / Σ UTF-8 bytes of the story text.
   - Report this for val and **test**. Test is evaluated once and that is logged.
2. **"llamacpp" protocol (secondary).**
   - Mirror `tools/perplexity/perplexity.cpp` at the pinned tag: tokenize `test.txt` with BOS, chunk at `n_ctx` 512, and score the second half of each chunk.
   - **Read the pinned source and confirm these details. Don't assume them.**
3. **Prompts.** 50 prompts: 25 handwritten story openings and 25 first sentences from **val** stories, never test.
4. **Generations.**
   - Greedy, plus sampled with T = 0.8, top-k 40, top-p 0.95 at seeds 0, 1, 2.
   - At most 300 new tokens, stopping at EOS.
5. **Generation metrics.**
   - Corpus-level distinct-1/2/3.
   - Mean within-sample rep-4: the fraction of repeated 4-grams.
   - EOS-reached rate and mean length.
   - The same metrics on 150 real val stories as a reference.
6. **Efficiency on one T4.**
   - Prefill tokens/s at batch 1 and context 512.
   - Naive decode tokens/s without a KV cache, labeled as not representative.
   - Peak memory.
   - Training throughput summary from Phase 7.
7. **Scaling.** Test PPL and BPB for the pilot (12.6M), the proxy (17.3M) and the final 100M model. Label the plot "different token budgets: confounded".
8. **Optional baseline.**
   - A public TinyStories checkpoint (for example `roneneldan/TinyStories-33M`) via `transformers`, BPB only, so the tokenizers are comparable.
   - Label it "baseline may have seen these stories in training: not a clean comparison".
9. **Error analysis.**
   - Tag 60 sampled generations (seed 0) with a taxonomy: name or entity inconsistency, repetition loop, logical contradiction, grammar error, no EOS or abrupt end, prompt ignored.
   - Add a per-position loss curve.
   - Inspect the 20 worst test stories by per-token NLL.
10. Run everything in one GPU session through `evaluate.py`, with deterministic settings.

**Coding-agent prompt**
```
CONTEXT
EdgeLM-100M final checkpoint (safetensors, edgelm.model.weights_io.load_weights) trained on
TinyStories; test/val shards are uint16 memmaps with *_doc_offsets.npy (start index of each doc;
each doc = [BOS=0] story [EOS=1]); test.txt = test stories joined by "\n\n"; tokenizer in HF
format. Generation helper: edgelm.inference.generate.generate (no KV cache).

SCOPE (Phase 8 only): evaluation library, CLI, prompts file, Kaggle eval notebook, report
templates. Do NOT retrain or modify model code.

FILES
src/edgelm/evaluation/perplexity.py, generation_eval.py, diversity.py, efficiency.py;
benchmarks/prompts/story_prompts.jsonl (50 lines {"id","source":"handwritten"|"val","prompt"});
scripts/evaluate.py; notebooks/kaggle/04_eval.ipynb; docs/evaluation_report.md and
docs/error_analysis.md (templates whose numbers are filled from JSON); tests/test_perplexity.py,
test_diversity.py, test_generation_eval.py.

INTERFACES
perplexity.py: doc_level_nll(model, tokens:np.memmap, offsets:np.ndarray, doc_text_bytes:np.ndarray,
  max_len:int=512, stride:int=256, batch_size:int=32, device) -> dict(nll_sum, n_targets, n_bytes,
  ppl, bpb, per_doc_nll:np.ndarray); sliding window scores each target token exactly once, BOS never
  a target, EOS always a target. llamacpp_protocol_ppl(model, token_ids:np.ndarray, n_ctx:int=512,
  device) -> dict(ppl, n_scored): implement after reading tools/perplexity/perplexity.cpp in
  third_party/llama.cpp (pinned) - replicate its BOS handling, chunking and "score second half"
  rule exactly; put a comment with the file path + line numbers you mirrored.
  per_position_loss(model, tokens, offsets, max_len=512) -> np.ndarray[max_len].
diversity.py: distinct_n(texts:list[str], n:int) -> float (corpus-level unique n-grams / total);
  rep_n(text:str, n:int=4) -> float (1 - unique/total within sample); word tokenization = lowercase
  whitespace split after stripping punctuation.
generation_eval.py: run_generations(model, tokenizer, prompts, modes=[greedy, sampled seeds 0,1,2],
  temperature=0.8, top_k=40, top_p=0.95, max_new_tokens=300) -> list[dict(prompt_id, mode, seed,
  text, n_tokens, hit_eos)]; summarize(gens) -> dict per mode.
efficiency.py: prefill_tok_per_s(model, batch, seq_len, iters), naive_decode_tok_per_s(...),
  peak_mem_gb(); all with torch.cuda.synchronize and warmup.
scripts/evaluate.py: --ckpt --data-dir --tokenizer-dir --split {val,test} --protocols doc,llamacpp
  --gens --efficiency --out benchmarks/results/eval_<name>.json [--baseline-hf <repo>]. Sets
  deterministic flags, records env (GPU, torch, commit, ckpt sha256, data meta sha256, timestamp).
  For --split test: append an entry to benchmarks/results/test_access_log.json and refuse a second
  test evaluation of the same ckpt sha unless --force-retest. Optional --baseline-hf computes BPB
  of an HF causal LM on the same test stories using its own tokenizer (transformers, eval only).
  --scaling mode evaluates a list of ckpts -> benchmarks/results/scaling.json.

TESTS
test_perplexity.py: test_uniform_logits_ppl_equals_vocab (model returning zeros -> ppl == V),
  test_sliding_window_scores_each_token_once (long doc), test_bos_not_target_eos_is_target,
  test_bpb_formula, test_llamacpp_protocol_chunking (synthetic sequence, count of scored tokens).
test_diversity.py: test_distinct_handmade, test_rep4_handmade, test_empty_text.
test_generation_eval.py: test_seeded_reproducible (tiny random model), test_hit_eos_flag,
  test_test_access_log_refuses_second_run.

DEFINITION OF DONE
CPU tests pass; evaluate.py runs end-to-end on a tiny random model + tiny fixture shards on CPU;
two consecutive runs produce identical JSON except timestamps; nothing outside Phase 8.
```

**Agent tier**
CHEAP. The metrics are standard. A STRONG review checks the protocols, especially that the llama.cpp protocol mirrors the pinned source.

**Review prompt**
```
Audit EdgeLM-100M evaluation. Verify: doc-level PPL token accounting (BOS/EOS, sliding window,
exactly-once), BPB denominator = text bytes, llamacpp protocol truly mirrors the pinned
perplexity.cpp (check cited lines), prompts contain no test-set text, test evaluated once
(access log), generation seeds fixed, baseline comparison labelled with its contamination caveat,
error-analysis taxonomy applied consistently (spot-check 10 tags). Flag any number in the reports
that is not traceable to eval JSON.
```

**Acceptance criteria**
- **P8-AC1:** Two runs produce identical JSON apart from timestamps, on the same GPU type.
- **P8-AC2:** The test access log shows exactly one test evaluation of the final checkpoint, and all earlier decisions used val.
- **P8-AC3:** `eval_100m.json` includes:
  - val and test PPL and BPB (doc protocol)
  - test PPL (llamacpp protocol)
  - generation metrics for each mode
  - efficiency metrics
  - environment and SHA-256 metadata
- **P8-AC4:** `error_analysis.md` has at least 60 tagged samples with a count per category, three examples per category, and the per-position loss plot.
- **P8-AC5:** The unit tests pass, including the uniform-logits PPL test (PPL = V).

**Tests**
Listed in the prompt.

**Metrics tracked**
- PPL and BPB for val and test.
- distinct-1/2/3, rep-4, EOS rate, length.
- Prefill and decode tokens/s, memory.
- Scaling points.

All of these are `[TO MEASURE]`.

**Compute budget: 2.0 GPU-h on Kaggle T4 ×2 (mostly one GPU)**

| Item | GPU-h |
|---|---|
| Doc-level PPL on val and test (a few million tokens) | 0.2 |
| llamacpp-protocol PPL | 0.1 |
| 200 generations × 300 tokens without a KV cache | 0.4 |
| Scaling evaluation of 3 checkpoints | 0.2 |
| Optional baseline | 0.2 |
| Efficiency | 0.2 |
| Setup and buffer | 0.7 |

**Time estimate**
5 h, including manual error analysis.

**Risks and fallbacks**
- Naive generation is too slow: reduce to 2 seeds, or batch prompts by padding to the left.
- Baseline download or architecture issues: drop the baseline. It's optional.

---

### Phase 8b: Gameplay feasibility (Tug of Words), ADR-022

> **Run 2 (ADR-022 addendum).** Run 1 failed AC1 only (30 balanced of 101). Run 2 scores all 150 triples in `benchmarks/steering/frames_v2.jsonl` (AC1 = balanced count ≥ 60, AC2–AC4 on the balanced triples, thresholds unchanged) and reports a supplementary clue-aware baseline (`src/edgelm/evaluation/assoc.py`, not an AC). It is the one permitted adjustment.

> **Amendment A1 (accepted 2026-12-26).** Added by ADR-022. Runs after Phase 8 and before Phase 9.
> If 8b fails, skip to Phase 9 and follow the original plan.

**Goal**
Measure, before any app work, whether clue sentences steer the base model `step_8170` between two
target words reliably enough for a fair, fun game, and whether it beats an n-gram baseline.

**Inputs / dependencies**
- Phase 7: `step_8170` (no fine-tuning).
- Phase 2: the train split (n-gram baseline, frame mining) and the val split (sanity checks). **Never test.**
- Phase 8: `edgelm.evaluation` (model loading, FP32 scoring).

**Files created or modified**
- `src/edgelm/evaluation/steering.py`: target scoring, log-odds, metrics.
- `src/edgelm/evaluation/ngram.py`: count-based n-gram baseline over the train token stream.
- `benchmarks/steering/frames.jsonl`: about 100 triples `{id, frame, a, b, clues_a[3], clues_b[3], clues_neutral[3], filler[2]}`.
- `scripts/steering_feasibility.py` → `benchmarks/results/steering_feasibility.json`.
- `docs/steering_feasibility.md` (rendered from the JSON).
- `tests/test_steering.py`.

**Definitions**
- **Targets** are single tokens with a leading space (`" box"`). With the dev-sample tokenizer,
  58 of 58 common story nouns checked are single tokens. The frame set uses the Phase 2 tokenizer and
  rejects any target that is not one token. Multi-token targets are out of scope for v1.
- **Score** = log P(a | context) − log P(b | context) at the frame's last position (log-odds, nats).
  The winner is the sign. Contexts are `[BOS] clue(s) frame`.
- **Clue validity:** a clue must not contain either target or an inflected form (plural, capitalized,
  `-s`/`-es`/`-ed`/`-ing`); the validator is deterministic and tested.

**Implementation steps**
1. **Frames.** About 100 (frame, a, b) triples: frames ending just before a concrete noun, pairs where
   both words are plausible. Frames and pairs are handwritten for plausibility (`benchmarks/steering/frames.jsonl`,
   101 triples, AI-drafted before any scoring; `frames_meta.json` records the author and SHA-256). The script
   reports train-split continuation counts for each pair as context, but they are not used to choose pairs.
2. **Clues.** For each triple: 3 clues favouring a, 3 favouring b, 3 neutral, and 2 neutral filler sentences.
3. **Measurements** (each for the transformer and the n-gram baseline):
   - **Balance:** |score| with no clue.
   - **Steerability:** share of single clues that move the score toward their target, and share that make their target the winner.
   - **Swing:** mean |Δscore| per clue.
   - **Recency:** for an a-clue followed by a b-clue (and the reverse), how often the last clue wins. This is the second-mover advantage.
   - **Long range:** steerability with the clue directly before the frame vs with 2 filler sentences in between.
4. **Baseline.** A count-based n-gram model over the train token stream. Its order and smoothing are fixed before the run and recorded.
5. **Report:** the JSON, the rendered report, and a list of the 10 best and 10 worst pairs for game balance.

**Acceptance criteria (thresholds fixed by ADR-022 before the run)**
- **P8b-AC1:** at least 60 of the triples are balanced with no clue: |score| ≤ ln 4 (neither word more than 4× likelier).
- **P8b-AC2:** on balanced triples, at least 80% of clues move the score toward their target, and at least 50% make their target the winner.
- **P8b-AC3:** the last clue wins in at most 80% of the two-clue sequences, so the first team is not doomed.
- **P8b-AC4:** with 2 filler sentences, the transformer's steer-to-win rate beats the n-gram baseline's by at least 15 percentage points.
- **P8b-AC5:** `steering_feasibility.json` records the frame-set SHA-256, the checkpoint SHA-256, the baseline settings and the environment; the unit tests pass.

**Decision rule.** All of AC1–AC5 pass → the pivot proceeds (Phase 9 with P9-AC9, Phase 10 game screen).
AC2 or AC4 fail → stop and decide: light SFT (a new ADR), a different game design, or the original plan.
AC1 or AC3 fail only → adjust the frame set or the rules, at most once, then re-run.

**Compute budget:** 0 GPU-h. CPU in `edgelm-dev`, minutes `[ESTIMATE]`.

**Time estimate:** 2–3 days, mostly building and reviewing the frame and clue set `[ESTIMATE]`.

**Risks and fallbacks**
- Clues written by the same person who picks the pairs can be unconsciously easy. Mitigation: draft the clues before seeing any model scores, and report the clue author.
- The n-gram baseline may already be strong at short range. That is expected; AC4 tests long range.
- If steering only works with very blunt clues, the game is less fun even when the ACs pass. Mitigation: a short playtest with 3–4 people before Phase 10 game work.

---

### Phase 9: Export and quantization

**Goal**
Export to HF Llama format and GGUF (F16, Q8_0, Q4_K_M) using the pinned llama.cpp. Prove parity with tokenizer and logit tests, measure quality loss from quantization, and benchmark on desktop CPU.

- **Part A runs on Day 2**, using random weights. It de-risks the whole export path before any GPU time is spent.
- **Part B runs on Day 7–8**, with the trained model.

**Inputs / dependencies**
- Part A: Phase 3 (model and `to_llama_config`), Phase 2 (tokenizer files) and the Phase 1 submodule.
- Part B: Phase 7 checkpoint and Phase 8 (llamacpp-protocol PPL, prompts and generation metrics).

**Files created or modified**
- `src/edgelm/export/to_hf.py`, `gguf_checks.py`, `logit_parity.py`
- `scripts/export_hf.py`, `scripts/convert_with_edgelm_pretok.py`, `scripts/build_llamacpp.ps1`, `scripts/quantize_all.ps1`, `scripts/check_llamacpp_pin.py`
- `benchmarks/llamacpp_bench.py`
- `experiments/quantization/report.md`
- `benchmarks/results/export_parity.json`, `quant_quality.json`, `cpu_bench.json`
- `tests/test_export_hf.py`, `test_tokenizer_llamacpp_parity.py` (`@llamacpp`), `test_gguf_parity.py` (`@llamacpp`), `test_gguf_metadata.py` (`@llamacpp`)

**Implementation steps**
1. **Build llama.cpp.** Build at the pinned tag on Windows (CMake, Release) into `third_party/llama.cpp/build`.
   - Create a **separate venv** for the converter using its requirements file, plus `pip install -e third_party/llama.cpp/gguf-py`. This avoids torch and transformers conflicts.
2. **`to_hf.py`.** Write the checkpoint to an HF directory:
   - `config.json` via `to_llama_config`
   - `model.safetensors` in FP32 (the release copy is also FP32)
   - tokenizer files
   - `generation_config.json`: BOS 0, EOS 1, `max_length` 512
   - Then verify that `transformers` loads it and that logits match EdgeLM.
3. **Convert.** Run `convert_hf_to_gguf.py --outtype f16`. It is expected to fail on the unknown pre-tokenizer hash.
   - `convert_with_edgelm_pretok.py` imports the pinned converter module. Find where `get_vocab_base_pre` lives at that tag; it has moved between versions.
   - It wraps that function: when the hash equals ours, return `"gpt-2"`. Otherwise defer to the original.
   - It then runs the converter's `main`. The submodule itself is never edited.
   - Justification for `gpt-2`: the tokenizer uses the GPT-2 ByteLevel regex, has no normalizer, and `ignore_merges=false`. Step 5 proves it.
4. **GGUF metadata check** (with the `gguf-py` reader):
   - arch `llama`, `context_length` 512, embedding 768, blocks 15, heads 12, KV heads 4
   - RoPE base 10000, RMS eps 1e-5
   - vocab 8192, tokenizer model `gpt2`, pre `gpt-2`
   - BOS 0, EOS 1, `add_bos_token` true
   - No `output.weight` when tied
5. **Tokenizer parity.**
   - Run `llama-tokenize` (or the tokenize tool at the pinned tag) with an ids-output flag on 2,000 test stories, and compare with HF ids, including BOS. The result must be 100% identical.
   - Also check a few stress strings: digits, multiple spaces, newlines, apostrophes.
6. **Logit parity.**
   - Reference: EdgeLM with FP16-rounded weights and FP32 compute.
   - Candidate: llama.cpp F16 on CPU.
   - Dump candidate logits with the tool in `examples/debug` (`--save-logits`) at the pinned tag. Verify the binary name and flags in the source. The fallback is `llama-cpp-python` (record its bundled llama.cpp version).
   - Data: 16 sequences × 128 tokens.
   - Thresholds, pre-registered: top-1 agreement ≥ 99.0%, mean KL ≤ 1e-3 nats per token, max |Δlogit| ≤ 0.1.
   - Rationale: ggml's CPU F16 matmul rounds activations to FP16, about 1e-3 relative error, and logits are of order 10.
   - Never relax a threshold without a written reason.
7. **Quantize** to Q8_0 and Q4_K_M with `llama-quantize`. Record file sizes and SHA-256s.
8. **Part B quality.**
   - Run `llama-perplexity` on `test.txt` at `-c 512` for F16, Q8_0 and Q4_K_M.
   - Save F16 logits with `--kl-divergence-base`, then run each quantized model with `--kl-divergence` to get mean KLD and same-top-token percentage.
   - Generate greedy outputs on the 50 prompts with fixed parameters for each format. Compute the Phase 8 diversity metrics and the **mean tokens until greedy output diverges from F16**.
   - Cross-runtime check: llamacpp-protocol PPL from PyTorch (Phase 8) vs F16 GGUF.
   - Optional: a blind side-by-side rating of F16 vs Q4_K_M on 20 prompts.
9. **CPU benchmark.** Run `llama-bench -m {f16, q8_0, q4_k_m} -p 128 -n 128 -t 4,8 -r 5 -o json`. Record the CPU model, RAM, OS and tag.
10. **`check_llamacpp_pin.py`.** Verify that the submodule commit, the `--version` output of the built binaries, and the Android CMake source path all point to the same commit.

**Coding-agent prompt**
```
CONTEXT
EdgeLM-100M: Llama-compatible model (HF-identical param names, HF rotate_half RoPE), custom 8192
byte-level BPE tokenizer (HF tokenizers, GPT-2 ByteLevel regex, no normalizer, BOS=0 added by
post-processor, EOS=1, PAD=2, tokenizer_config add_bos_token true). llama.cpp is a submodule at
third_party/llama.cpp pinned to a release tag; developer machine is Windows (PowerShell), so
scripts are .ps1 or Python. edgelm.export.hf_config.to_llama_config exists (Phase 3).

SCOPE (Phase 9 only): HF export, GGUF conversion wrapper, metadata/tokenizer/logit parity, quantization
scripts, benchmarks, quantization report. Do NOT modify the llama.cpp submodule; do NOT modify model
code; do NOT write custom kernels.

FILES
src/edgelm/export/to_hf.py: export_hf(ckpt_path, tokenizer_dir, out_dir, dtype="float32") -> Path
  (config.json via to_llama_config, model.safetensors with HF keys, tokenizer files copied,
  generation_config.json {bos_token_id 0, eos_token_id 1, pad_token_id 2, max_length 512});
  verify_hf_export(out_dir, ckpt_path, n_seqs=4, seq_len=64) -> max_abs_diff (transformers
  LlamaForCausalLM fp32 vs EdgeLM fp32).
scripts/export_hf.py (CLI wrapper).
scripts/convert_with_edgelm_pretok.py: run with the converter venv. Locate, in the pinned
  converter, the function that maps the tokenizer hash to a pre-tokenizer name (named
  get_vocab_base_pre in recent versions; its module may be convert_hf_to_gguf.py or a conversion/
  package - inspect the source, do not guess). Monkeypatch it: compute our hash using the
  converter's own hashing code path; if equal return "gpt-2", else call the original. Then invoke
  the converter entry point with passthrough args (--outtype f16 --outfile ...). Print the hash and
  the chosen pre-tokenizer name.
scripts/build_llamacpp.ps1: cmake -B build -DCMAKE_BUILD_TYPE=Release (+ -DLLAMA_CURL=OFF if the
  option exists at the tag), cmake --build build --config Release -j; print built binary paths.
scripts/quantize_all.ps1: F16 -> Q8_0, Q4_K_M via llama-quantize; write sizes + sha256 to
  benchmarks/results/quant_files.json.
src/edgelm/export/gguf_checks.py: read_gguf_metadata(path) via gguf-py GGUFReader;
  assert_metadata(path, expected:dict) (arch llama, context_length 512, embedding_length 768,
  block_count, head_count 12, head_count_kv, rope freq base, rms eps, vocab size 8192, tokenizer
  model gpt2, pre gpt-2, bos 0, eos 1, add_bos true, no output.weight when tied).
src/edgelm/export/logit_parity.py: torch_logits_fp16_weights(ckpt, token_batches) (cast weights to
  fp16 then back to fp32, compute fp32); llamacpp_logits(gguf, token_batches, tool) using the
  logits-dump tool in third_party/llama.cpp/examples/debug (--save-logits; confirm binary name
  and file format by reading its source/README at the pinned tag) or llama-cpp-python if
  --backend llama-cpp-python; compare(a, b) -> dict(top1_agreement, mean_kl, max_abs, mean_abs).
  Thresholds: top1 >= 0.99, mean_kl <= 1e-3, max_abs <= 0.1 (constants in one place).
benchmarks/llamacpp_bench.py: wraps llama-tokenize (2,000 test stories + stress strings; compare
  ids to HF incl. BOS), llama-perplexity (-c 512 on test.txt for each GGUF; also
  --kl-divergence-base on F16 then --kl-divergence for each quant; parse PPL, mean KLD, same-top-p),
  greedy generations per GGUF on benchmarks/prompts/story_prompts.jsonl (fixed seed, temp 0,
  max 300 tokens) + tokens-until-divergence vs F16, llama-bench -p 128 -n 128 -t 4,8 -r 5 -o json.
  Writes benchmarks/results/{export_parity.json, quant_quality.json, cpu_bench.json} with env info
  (CPU model, RAM, OS, llama.cpp commit).
scripts/check_llamacpp_pin.py: submodule commit == binaries' --version commit == path referenced by
  android/app/src/main/cpp/CMakeLists.txt (skip android check if file absent).
experiments/quantization/report.md: template rendered from the JSON files.
tests/test_export_hf.py (CPU, CI): tiny random model -> export -> transformers logits max abs <= 1e-4;
  tied export omits lm_head. @llamacpp tests: test_gguf_metadata, test_tokenizer_llamacpp_parity
  (100% equal), test_gguf_f16_logit_parity (thresholds above), test_quantized_files_load.

DEFINITION OF DONE
Part A: whole pipeline passes on a random-init tiny model (d=256, L=2, ffn=768, vocab 8192, real
tokenizer) AND a random-init full 100M model; all @llamacpp tests pass locally; JSON outputs written.
Nothing outside Phase 9 implemented.
```

**Agent tier**
STRONG. Tokenizer aliasing, converter internals and numerical tolerances are exactly where subtle and permanent bugs hide.

**Review prompt**
```
Audit EdgeLM-100M export. Confirm: pre-tokenizer aliasing to "gpt-2" is justified by an identical
regex AND identical flags (add_bos, ignore_merges, clean_spaces) and proven by 100% tokenizer parity
incl. stress strings; GGUF metadata matches the spec; logit-parity reference uses fp16-rounded
weights; thresholds were not loosened; quant metrics come from llama-perplexity at the pinned tag;
PyTorch-vs-GGUF PPL uses the same protocol; one llama.cpp commit is used everywhere. Report any
mismatch with evidence.
```

**Acceptance criteria**
- **P9-AC1:** HF export logits match EdgeLM with max |Δ| ≤ 1e-4 in FP32.
- **P9-AC2:** The GGUF metadata assertions all pass.
- **P9-AC3:** Tokenizer parity is 100% on 2,000 stories plus the stress strings, including BOS.
- **P9-AC4:** F16 logit parity meets all three thresholds: top-1 ≥ 99%, mean KL ≤ 1e-3, max |Δ| ≤ 0.1.
- **P9-AC5:** |PPL_PyTorch − PPL_GGUF-F16| / PPL_PyTorch ≤ 0.5% under the llamacpp protocol.
- **P9-AC6:** For Q8_0 and Q4_K_M, the following are all measured and stored in `quant_quality.json`:
  - PPL, ΔPPL vs F16 and mean KLD
  - same-top-token percentage
  - size and SHA-256
  - distinct-n, rep-4 and tokens until divergence
- **P9-AC7:** `cpu_bench.json` covers 3 formats × 2 thread counts.
- **P9-AC8:** `check_llamacpp_pin.py` passes.
- **P9-AC9 (Amendment A1, if Phase 8b passed):** on the Phase 8b contexts, Q8_0 and Q4_K_M pick the same winner as PyTorch FP32 in at least 98% of contexts; the mean |Δ log-odds| is recorded in `quant_quality.json`.

**Tests**
Listed in the prompt.

**Metrics tracked**
- Parity statistics.
- PPL, ΔPPL, KLD and same-top-token percentage.
- File sizes.
- Desktop prompt and decode tokens/s.

All of these are `[TO MEASURE]`.

**Compute budget**
0 GPU-h. Everything runs on the local desktop CPU.

**Time estimate**
6 h: 2 h for Part A and 4 h for Part B.

**Risks and fallbacks**
- The logits-dump tool is missing or changed at the tag: use `llama-cpp-python`, and accept and record the version skew.
- Parity fails because of RoPE or Q/K permutation: re-run the HF parity test, then inspect the converter's Llama permute against our layout.
- Q4_K falls back on some tensor: the dimensions are already multiples of 256, so inspect the quantize log.

---

### Phase 10: Android deployment

**Goal**
A Kotlin and Jetpack Compose app that runs the Q4_K_M GGUF through llama.cpp (NDK, JNI) fully offline, with streamed story generation, a stop button, and measured on-device speed and RAM.

> **Amendment A1 (ADR-022).** If Phase 8b passes, the app's headline screen is the Tug of Words game (pass-and-play on one phone, scored from next-token logits) and the story screen below stays as a secondary mode, so P10-AC1..7 still apply. The game screen's acceptance criteria are written at the start of Phase 10 from the Phase 8b results. Still no INTERNET permission: single-device play only.

**Inputs / dependencies**
- Part A, Days 3–6: the Phase 1 submodule and a GGUF from the spike or pilot (the pilot model uses F16 or Q8_0; its d of 384 isn't k-quant friendly).
- Part B, Days 8–9: the Phase 9 Q4_K_M model and the Phase 8 prompts.
- Hardware: an arm64 Android phone with USB debugging, Android Studio with the NDK and CMake.

**Files created or modified**
- `android/settings.gradle.kts`, `android/build.gradle.kts`, `android/app/build.gradle.kts`, `android/app/src/main/AndroidManifest.xml`
- `android/app/src/main/cpp/CMakeLists.txt`, `android/app/src/main/cpp/edgelm_jni.cpp`
- `android/app/src/main/java/dev/edgelm/story/`: `MainActivity.kt`, `EdgeLmNative.kt`, `LlamaEngine.kt`, `ModelInstaller.kt`, `StoryViewModel.kt`, `GenerationParams.kt`, `ui/StoryScreen.kt`, `ui/StatsBar.kt`
- `android/app/src/test/.../StoryViewModelTest.kt`, `android/app/src/androidTest/.../EngineInstrumentedTest.kt`
- `scripts/stage_android_model.ps1`
- `benchmarks/android/profile_protocol.md`, `benchmarks/results/android_<device>.json`
- `docs/android.md`

**Implementation steps**
1. **Project setup.**
   - Android Studio stable, with the NDK installed side by side. Record the NDK version.
   - minSdk 28, `abiFilters` set to `arm64-v8a` only.
   - Use the CMake setup of llama.cpp's `examples/llama.android` at the pinned tag as the reference.
2. **`CMakeLists.txt`.**
   - `add_subdirectory` the submodule through a relative path.
   - Turn off tests, examples, server and any network or curl or OpenSSL options. Set `GGML_NATIVE=OFF`.
   - Copy the example's per-ABI flags.
   - **Force Release native builds even for the debug app variant**: debug ggml builds are dramatically slower and would invalidate profiling.
3. **`edgelm_jni.cpp`, using the `llama.h` API at the pinned tag.**
   - Initialize the backend, load the model (mmap), and create a context (`n_ctx` 512, `n_batch` 512, configurable threads).
   - Tokenize with special tokens, so BOS is added. Decode the prompt as one batch.
   - Build a sampler chain: top-k, top-p, temperature and a seeded distribution sampler, with greedy mode as an option.
   - Run the token loop until EOG, `max_tokens` or a full context. Check an atomic stop flag every token.
   - **Buffer UTF-8 bytes** until there's a complete code point before calling `NewStringUTF`. Invalid sequences crash the JNI.
   - Time prefill and decode with `std::chrono`, which is stable across API versions.
4. **Kotlin API.** `EdgeLmNative` declares the `external` functions. `LlamaEngine` uses a single-thread dispatcher and exposes `generate(): Flow<GenEvent>`, with `Token`, `Done(stats)` and `Error` events.
5. **`ModelInstaller`.**
   - Copy `assets/edgelm-100m-q4_k_m.gguf` to `filesDir` on first run, with progress.
   - Verify the SHA-256 against a `BuildConfig` constant. Skip the copy if the file is present and valid.
   - Use `noCompress += "gguf"` for the asset.
6. **UI.** Build the Compose `StoryScreen`:
   - Prompt field and sample-prompt chips.
   - Generate and Stop buttons.
   - Streaming text.
   - A stats bar with prompt ms, prompt and decode tokens/s, and token count.
   - A settings sheet for temperature, top-k, top-p, max tokens, seed and threads.
   - Label it "story continuation", not chat.
7. **Manifest.** **No `INTERNET` permission.**
8. **Tests.** A ViewModel unit test with a fake engine. An instrumented test that installs the model, generates 16 greedy tokens, and asserts output is non-empty and EOS handling works. Also report whether the first tokens match the desktop greedy output; ARM and x86 SIMD can legitimately differ.
9. **Profiling protocol.**
   - Release build, airplane mode, screen on, device at room temperature.
   - One warm-up run, then 5 measured runs.
   - Prompts: a short ~10-token prompt, and a 128-token prompt for prefill.
   - 256 new tokens with greedy decoding, at 2 and 4 threads.
   - Record the median and IQR, PSS from `dumpsys meminfo`, device model and SoC (`getprop`), Android version, APK size and model size.
10. **Offline verification.**
    - Airplane mode on and Wi-Fi off, fresh install, first-run copy, generation.
    - Record the screen with `adb shell screenrecord`.
    - Run `apkanalyzer manifest permissions` on the APK.
11. Record the demo footage. Phase 11 scripts the video.

**Coding-agent prompt**
```
CONTEXT
EdgeLM-100M is a 100M-param Llama-architecture story model (not instruction-tuned) exported to GGUF
(Q4_K_M ~60-70 MB, ctx 512, BOS added by tokenizer, EOS ends generation). llama.cpp is a git
submodule at <repo>/third_party/llama.cpp pinned to a release tag; its examples/llama.android shows
the official CMake integration (add_subdirectory of the llama.cpp root, per-ABI flags) - use it as the
reference for build flags only; write our own small JNI for raw text completion (no chat templates).
Dev machine: Windows, repo at C:\dev\EdgeLM-100M (no spaces). Target: arm64-v8a phones, minSdk 28.
The app must work with NO network permission at all.

SCOPE (Phase 10 only): Android Gradle project under android/, JNI bridge, Compose UI, model
installer, tests, model-staging script, profiling protocol doc. Do NOT modify llama.cpp or any
Python code.

FILES
android/settings.gradle.kts, android/build.gradle.kts, android/app/build.gradle.kts
  (namespace dev.edgelm.story; Kotlin + Compose (Material3); ndk abiFilters arm64-v8a;
  externalNativeBuild cmake path src/main/cpp/CMakeLists.txt with arguments forcing
  -DCMAKE_BUILD_TYPE=Release for all variants; androidResources noCompress += "gguf";
  BuildConfig field MODEL_SHA256 read from gradle property edgelm.modelSha256),
android/app/src/main/AndroidManifest.xml (NO INTERNET permission),
android/app/src/main/cpp/CMakeLists.txt (add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/../../../../../third_party/llama.cpp build-llama);
  disable tests/examples/server/curl/openssl options that exist at the pinned tag; GGML_NATIVE OFF;
  per-ABI flags copied from examples/llama.android at the tag; add_library(edgelm SHARED edgelm_jni.cpp);
  link llama, android, log),
android/app/src/main/cpp/edgelm_jni.cpp,
android/app/src/main/java/dev/edgelm/story/{MainActivity.kt, EdgeLmNative.kt, LlamaEngine.kt,
  ModelInstaller.kt, StoryViewModel.kt, GenerationParams.kt, ui/StoryScreen.kt, ui/StatsBar.kt},
android/app/src/test/java/dev/edgelm/story/StoryViewModelTest.kt,
android/app/src/androidTest/java/dev/edgelm/story/EngineInstrumentedTest.kt,
scripts/stage_android_model.ps1 (copy a GGUF into android/app/src/main/assets/, compute sha256, write
  edgelm.modelSha256 into android/gradle.properties), benchmarks/android/profile_protocol.md, docs/android.md.

INTERFACES (Kotlin)
object EdgeLmNative { init { System.loadLibrary("edgelm") }
  external fun loadModel(path: String, nCtx: Int, nThreads: Int): Long   // 0 on failure
  external fun generate(handle: Long, prompt: String, maxTokens: Int, temperature: Float, topK: Int,
                        topP: Float, seed: Int, greedy: Boolean, cb: TokenCallback): Int // tokens generated, <0 error
  external fun requestStop(handle: Long)
  external fun lastStatsJson(handle: Long): String // {"n_prompt","prompt_ms","n_gen","gen_ms"}
  external fun freeModel(handle: Long) }
fun interface TokenCallback { fun onToken(piece: String): Boolean } // return false to stop
class LlamaEngine(context): suspend fun ensureLoaded(): Result<Unit>; fun generate(prompt: String,
  p: GenerationParams): Flow<GenEvent>; fun stop(); fun close(). Runs all native calls on one
  dedicated single-thread dispatcher; callbackFlow bridges tokens.
sealed interface GenEvent { data class Token(val text: String); data class Done(val stats: GenStats);
  data class Error(val message: String) }
ModelInstaller.install(context, assetName, expectedSha256, onProgress:(Float)->Unit): File
  (copy to filesDir via temp file + rename; verify sha256; skip when valid file exists).
StoryViewModel: StateFlow<StoryUiState(text, isGenerating, stats, installProgress, error, params)>.

JNI REQUIREMENTS (edgelm_jni.cpp, llama.h at the pinned tag - read the header, do not assume APIs)
backend init once; model load with mmap; context n_ctx/n_batch=512, threads from arg; tokenize prompt
with add_special=true (BOS); if prompt tokens >= n_ctx-1 return error; decode prompt in one batch;
sampler chain: greedy, or top_k -> top_p -> temp -> dist(seed); loop: sample, stop on end-of-generation
token / maxTokens / context full / stop flag (std::atomic<bool>); detokenize piece to bytes; append to
a UTF-8 pending buffer and emit only complete code points via NewStringUTF; flush remainder at end;
call cb.onToken on the calling thread (same JNIEnv); time prefill and decode with std::chrono;
free sampler/context/model in freeModel; no exceptions across JNI; log via __android_log_print.

UI: StoryScreen with prompt TextField, 4 sample-prompt chips, Generate/Stop button, scrollable
streaming text, StatsBar ("prefill X tok/s | decode Y tok/s | N tokens"), settings bottom sheet
(temperature 0.8, top-k 40, top-p 0.95, max tokens 300, seed 42, threads 4, greedy toggle), first-run
install progress. Title "EdgeLM Story" with subtitle "on-device story continuation".

TESTS
StoryViewModelTest (fake engine): state transitions idle->generating->done, stop mid-stream,
  error surfaced. EngineInstrumentedTest (device): install model, loadModel != 0, greedy 16 tokens
  non-empty, generate twice in a row, requestStop halts, emoji prompt does not crash.

DEFINITION OF DONE
./gradlew assembleRelease and assembleDebug succeed on Windows from a clean checkout after
scripts/stage_android_model.ps1; unit tests pass; instrumented test passes on a device; merged
manifest has no android.permission.INTERNET; nothing outside Phase 10 implemented.
```

**Agent tier**
STRONG. NDK, CMake, JNI lifetimes, UTF-8 edge cases and a churning llama.cpp C API demand real debugging skill.

**Review prompt**
```
Audit EdgeLM-100M Android app. Check: JNI never calls NewStringUTF on partial UTF-8; JNIEnv used only
on the calling thread; all native calls serialized on one thread; resources freed on every path;
stop flag atomic and checked each token; native lib built Release in all variants; no INTERNET
permission in the MERGED manifest (dependencies can add it); model sha256 verified before load;
llama.h calls match the pinned header. Review profiling numbers for protocol compliance (release
build, airplane mode, warm-up, 5 runs, median).
```

**Acceptance criteria**
- **P10-AC1:** `assembleRelease` builds an arm64-v8a APK from a clean checkout on Windows, after the model is staged.
- **P10-AC2:** `apkanalyzer manifest permissions` lists no `android.permission.INTERNET`.
- **P10-AC3:** In airplane mode, a fresh install goes through the first-run copy with verified SHA-256 and streams generated tokens. A screen recording is saved.
- **P10-AC4:** Stop halts generation within one token step. The app survives 20 consecutive generations and a screen rotation without crashing.
- **P10-AC5:** An emoji or non-ASCII prompt doesn't crash the app.
- **P10-AC6:** `android_<device>.json` holds measured values:
  - prefill and decode tokens/s (median of 5)
  - PSS in MB
  - APK and model size
  - device, SoC and OS
  - thread count
- **P10-AC7:** The instrumented test passes on the physical device.

**Tests**
Listed in the prompt.

**Metrics tracked**
- On-device prefill and decode tokens/s.
- PSS.
- APK size.
- Cold-start and first-run copy time.

All of these are `[TO MEASURE]`. The expected decode speed is 40–150 tokens/s on a recent mid- to high-end arm64 phone `[ESTIMATE]`. Each token streams about 65 MB of weights; at 15–40 GB/s effective bandwidth the upper bound is 230–600 tokens/s, but small models are dominated by overhead.

**Compute budget**
0 GPU-h. Work runs on the local machine and a phone.

**Time estimate**
12 h: 6 h for Part A and 6 h for Part B.

**Risks and fallbacks**
- The llama.cpp C API changed at the tag: follow the pinned header and `examples/llama.android`'s native code.
- Slow speed: check the build is Release, try 4 threads on big cores, and check for thermal throttling.
- The device lacks dotprod or i8mm: decode is slower, so report it honestly.
- Gradle or NDK path issues on Windows: use the short repo path and enable long paths in git.

---

### Phase 11: Portfolio release

**Goal**
Publish the model, GGUFs and docs, where every number in the README and model card is rendered from measured results JSON. Also produce the ablation report, blog outline and demo-video script.

> **Amendment A1 (ADR-022).** If Phase 8b passed, the README and demo video lead with the Tug of Words game and include the Phase 8b results (steerability, transformer vs n-gram) and P9-AC9. The no-placeholder rule is unchanged.

**Inputs / dependencies**
All earlier phases, especially every file in `benchmarks/results/*.json`.

**Files created or modified**
- `docs/templates/README.md.j2`, `docs/templates/MODEL_CARD.md.j2`
- `README.md`, `MODEL_CARD.md` (rendered)
- `scripts/render_docs.py`, `scripts/publish_hf.py`
- `docs/ablation_report.md` (final), `docs/blog_outline.md`, `docs/demo_video_script.md`
- `.github/workflows/ci.yml` (adds a docs-check job)
- `tests/test_render_docs.py`

**Implementation steps**
1. **Templates.** Numbers appear only as `{{ m("eval_100m.test.doc.ppl", fmt=".2f") }}`.
   - The `m()` helper reads `benchmarks/results/*.json`. A missing key is a render error.
2. **`render_docs.py`.**
   - Renders the README and model card.
   - Refuses to finish if the rendered output contains `[ESTIMATE]`, `[TO MEASURE]` or `{{`.
   - Writes an appendix table that maps each number to its JSON key.
3. **Model card sections:**
   - Model details: the architecture table with computed parameter counts.
   - Intended use and out-of-scope use.
   - Training data: the TinyStories V2-GPT4 license (as on the dataset card), filtering, split and contamination report.
   - Training procedure: hardware, measured GPU-h, tokens, epochs and hyperparameters.
   - Evaluation tables.
   - Quantization table.
   - On-device table.
   - Limitations: synthetic GPT-4 data, simple vocabulary, not instruction-following, may be repetitive or incoherent, no safety tuning.
   - Energy: an upper bound from TDP, measured GPU-h × 2 × 70 W, labeled as a TDP upper bound.
   - Usage snippets for `transformers`, llama.cpp and Android.
   - Files with SHA-256s, and citations.
4. **`publish_hf.py`.**
   - Uploads to the public model repo: `config.json`, `model.safetensors`, tokenizer files, `generation_config.json`, `gguf/*.gguf`, `eval/*.json` and `MODEL_CARD.md` (as `README.md` on the Hub).
   - Verifies the SHA-256s after upload.
   - Supports `--dry-run`.
5. **Post-publish check.** In a fresh venv, run `LlamaForCausalLM.from_pretrained(repo)` and generate. Download the GGUF and run `llama-cli` at the pinned tag.
6. **`blog_outline.md`.** Sections:
   1. Why a 100M model on a phone.
   2. Data and tokenizer, including the llama.cpp pre-tokenizer lesson.
   3. Architecture and parameter math.
   4. Training on free T4s: FP16 and resumable DDP.
   5. Ablations.
   6. Evaluation and error analysis.
   7. Quantization trade-offs.
   8. Android: JNI, UTF-8 and profiling.
   9. What I'd do next.
7. **`demo_video_script.md`.** A 90-second shot list:
   - Airplane-mode toggle.
   - Cold start.
   - Prompt and stream.
   - Stats bar.
   - Stop button.
   - Quantization comparison slide.
   - Repo and Hub links.
8. Run the release gate (§8).

**Coding-agent prompt**
```
CONTEXT
EdgeLM-100M is complete: results live in benchmarks/results/*.json (eval_100m, scaling, ablations,
pretrain_summary, export_parity, quant_quality, quant_files, cpu_bench, android_<device>). Docs must
contain ONLY measured numbers, each traceable to a JSON key. HF Hub publishing uses HF_TOKEN from env.

SCOPE (Phase 11 only): doc templates + renderer, publishing script, release docs, CI docs check.
Do NOT change any results JSON or code outside these files.

FILES
docs/templates/README.md.j2, docs/templates/MODEL_CARD.md.j2 (sections listed below),
scripts/render_docs.py: Jinja2 render with helper m(key:str, fmt:str|None) where key =
  "<json_basename>.<dotted.path>"; missing key -> hard error naming the key; after render, fail if
  output contains "[ESTIMATE]", "[TO MEASURE]", "{{" or "}}"; append "Number provenance" table
  (rendered value -> key); --check mode renders to a temp dir and diffs against committed files
  (CI uses this).
scripts/publish_hf.py: --repo-id --hf-dir --gguf-dir --results-dir [--dry-run]; uploads config.json,
  model.safetensors, tokenizer files, generation_config.json, gguf/*.gguf, eval/*.json, and
  MODEL_CARD.md as README.md; after upload, re-downloads file metadata and verifies sha256 against
  benchmarks/results/quant_files.json and local hashes.
docs/ablation_report.md (final, rendered from ablations.json), docs/blog_outline.md,
docs/demo_video_script.md (90 s shot list with timings and on-screen captions),
.github/workflows/ci.yml: add job docs-check running `python scripts/render_docs.py --check`.
tests/test_render_docs.py: test_missing_key_errors, test_placeholder_detection,
  test_provenance_table_complete, test_check_mode_detects_drift.

MODEL CARD SECTIONS: Model details (architecture table; params computed); Intended use / out of
scope; Training data (TinyStories V2-GPT4, license per dataset card, cleaning, split, contamination);
Training procedure (hardware, GPU-h, tokens, epochs, hyperparameters); Evaluation (val/test PPL &
BPB, generation metrics, scaling, optional baseline with caveat); Quantization (F16/Q8_0/Q4_K_M:
size, PPL, dPPL, KLD, same-top-p, divergence); On-device performance (device, tok/s, PSS);
Limitations & risks; Energy (upper bound from TDP: gpu_hours * 2 * 70 W, labelled as such);
How to use (transformers, llama.cpp CLI, Android); Files & sha256; Citation.

DEFINITION OF DONE
render_docs produces README.md and MODEL_CARD.md with zero placeholders from the real JSON; CI
docs-check green; publish_hf.py --dry-run lists exactly the intended files; nothing outside Phase 11.
```

**Agent tier**
CHEAP. This is docs and templating. The rendering guard enforces honesty mechanically.

**Review prompt**
```
Release audit for EdgeLM-100M. Read README.md and MODEL_CARD.md as a skeptical hiring manager:
is every number traceable (provenance table), are limitations and caveats (single-seed ablations,
proxy scale, baseline contamination, TDP energy upper bound) stated, are claims proportional to
evidence, do usage snippets actually run? Execute the release gate checklist and list any item
that is not demonstrably true.
```

**Acceptance criteria**
- **P11-AC1:** The rendered docs contain no placeholders, and every number has a provenance entry.
- **P11-AC2:** The CI docs check is green.
- **P11-AC3:** In a fresh environment, `transformers` loads the model from the Hub and generates, the GGUF runs with `llama-cli`, and the SHA-256s match.
- **P11-AC4:** Every release gate (§8) item is checked off.

**Tests**
`test_render_docs.py`, as listed above.

**Metrics tracked**
None new.

**Compute budget**
0 GPU-h.

**Time estimate**
5 h.

**Risks and fallbacks**
- A measurement is missing: remove that claim. Never estimate it in the docs.
- The Hub upload fails partway: `publish_hf.py` is idempotent with SHA-256 verification, so rerun it.

---

## 4. Day-by-day schedule (10 days)

| Day | Work | Kaggle GPU? | GPU-h |
|---|---|---|---|
| 1 | P1 foundation and the quota-accounting check. P2 code and tests on a 1% sample. Launch the Kaggle **CPU** data-prep notebook unattended. | Quota check only | ~0.15 (from contingency) |
| 2 | P2: verify outputs and publish the Kaggle Dataset. P3 model and parity. **P9-A export dry run with random weights**: converter wrapper, tokenizer and logit parity. | No | 0 |
| 3 | P4 training engine and CPU DDP and resume tests. P10-A: Android Studio and NDK setup, llama.cpp arm64 build, JNI skeleton. | No | 0 |
| 4 | **P5 pilot**: overfit test, throughput sweep, pilot run, kill and resume, 100M smoke test. Export the pilot to GGUF, which gives the first on-device text (P10-A). | **Yes** | 3 |
| 5 | **P6 ablations** run and the config is decided. Compute the token budget, freeze `edgelm_100m.yaml` and tag it. **Evening: P7 session A starts** as a commit run overnight. | **Yes** | 4 + 9 (session A, overnight) |
| 6 | Verify session A. Write P8 eval code and tests. P10-A: streaming, UI and installer. **Evening: P7 session B starts** overnight. | **Yes** | 9 (session B) |
| 7 | Verify the final checkpoint. **P8 evaluation run.** P9-B export, quantization and parity with the trained model. | **Yes** | 2 |
| 8 | P9-B quantization quality and desktop CPU benchmarks. P10-B: real model in the app and on-device profiling. Contingency window for reruns. | Only if needed | 0–3 |
| 9 | P10-B offline verification and demo recording. P8 error analysis write-up. P11 templates. | No | 0 |
| 10 | P11 render docs, run the release gate, publish to the HF Hub, blog outline, demo video. | No | 0 |

**Seven-day compression.** Only try this if the P4 tests pass on the first try:
- Merge Days 1–2.
- Run the pilot on Day 3 and the ablations plus session A on Day 4.
- Overlap all of P10 with training.

The 10-day plan is the default. A weekly quota reset inside the window is a second contingency, not planned capacity; check the reset time on your Kaggle profile.

---

## 5. GPU-hour ledger

| Phase | Planned GPU-h | Where | What it buys |
|---|---|---|---|
| P5 Pilot | 3.0 | Kaggle T4 ×2 | GPU path proven, throughput and memory measured, kill and resume proven |
| P6 Ablations | 4.0 | Kaggle T4 ×2 | GQA/MHA and tied/untied decisions, LR stability |
| P7 Full pretrain (session A) | 9.0 | Kaggle T4 ×2 | About 50% of the token budget |
| P7 Full pretrain (session B) | 9.0 | Kaggle T4 ×2 | The remainder, plus the final checkpoint |
| P8 Evaluation | 2.0 | Kaggle T4 ×2 (mostly 1 GPU) | Test PPL, generations, scaling, efficiency |
| P8b Gameplay feasibility (A1) | 0 | Local CPU (`edgelm-dev`) | Whether clues steer the base model; transformer vs n-gram |
| Contingency | 3.0 | Kaggle T4 ×2 | Priority: (1) a dead session in P7, (2) a failed ablation rerun, (3) eval rerun |
| P1–P4, P9–P11 | 0 | Local CPU, Kaggle CPU, phone | — |
| **Total** | **30.0** | | |

Unused P6 hours and the Day-1 quota check (about 0.15) are booked against contingency. Never extend P7 beyond its schedule except to replace time lost to a dead session.

---

## 6. Kaggle session playbook

### 6.1 One-time setup
1. Phone-verify your Kaggle account so GPU and internet are available.
2. Add **Secrets** (Add-ons → Secrets): `HF_TOKEN` (write scope) and `WANDB_API_KEY`. Attach them to each notebook.
3. Create the private HF repo `<user>/edgelm-100m-ckpt`. The trainer also creates it if it's missing.
4. Attach the Kaggle Dataset `edgelm-tinystories-v1` as input.
5. Notebook settings: Accelerator **GPU T4 ×2**, Internet **On**.
6. For unattended runs, use **Save Version → Save & Run All (Commit)**. Interactive sessions are only for debugging, because they can idle-timeout.

### 6.2 Cell sequence for starting *or* resuming a session (same cells; `--resume auto` decides)

**Cell 1: environment check.** Don't import torch with CUDA in the kernel itself.
```bash
!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
!python -c "import torch,sys;print(sys.version);print(torch.__version__, torch.version.cuda, torch.cuda.device_count())"
!df -h /kaggle/working | tail -1
```
**Cell 2: secrets to environment.** Child processes inherit these.
```python
import os
from kaggle_secrets import UserSecretsClient
s = UserSecretsClient()
os.environ["HF_TOKEN"] = s.get_secret("HF_TOKEN")
os.environ["WANDB_API_KEY"] = s.get_secret("WANDB_API_KEY")
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["NCCL_DEBUG"] = "WARN"
# os.environ["NCCL_P2P_DISABLE"] = "1"   # uncomment only if NCCL init hangs
```
**Cell 3: code at a pinned tag.**
```bash
!git clone --depth 1 --branch pretrain-v1 https://github.com/<user>/EdgeLM-100M.git /kaggle/working/code
%cd /kaggle/working/code
!pip install -q -e . --no-deps && git rev-parse HEAD && python scripts/check_env.py
```
**Cell 4: data integrity.**
```bash
!python scripts/verify_shards.py --data-dir /kaggle/input/edgelm-tinystories-v1
```
**Cell 5: fetch the latest checkpoint.** On the first session this prints "none".
```bash
!python scripts/fetch_checkpoint.py --repo-id <user>/edgelm-100m-ckpt --dest /kaggle/working/ckpt
```
**Cell 6: preflight.** Check the printed resume step, tokens seen, steps remaining and the projected stop step for this session.
```bash
!python scripts/preflight.py --config configs/edgelm_100m.yaml --ckpt-dir /kaggle/working/ckpt \
   --data-dir /kaggle/input/edgelm-tinystories-v1
```
**Cell 7: launch.**
```bash
!mkdir -p /kaggle/working/logs && torchrun --standalone --nproc_per_node=2 scripts/train.py \
   --config configs/edgelm_100m.yaml --resume auto --max-session-hours 8.6 \
   --data-dir /kaggle/input/edgelm-tinystories-v1 --ckpt-dir /kaggle/working/ckpt \
   --override train.hub_repo_id=<user>/edgelm-100m-ckpt \
   2>&1 | tee -a /kaggle/working/logs/session_$(date +%Y%m%d_%H%M).log
```
**Cell 8: verify before the session ends.**
```bash
!python scripts/verify_checkpoint.py --repo-id <user>/edgelm-100m-ckpt --expect-step-ge <END_STEP_FROM_PREFLIGHT>
!tail -n 20 /kaggle/working/logs/*.log
```

### 6.3 Resume verification (first 10 minutes of every resumed session)

| Check | Pass condition |
|---|---|
| W&B run id | Same as the previous session. Steps continue with no reset to 0. |
| Step / LR | The first logged step is the checkpoint step + `log_every`, and the LR equals `lr_at(step)`. |
| Loss | Within ±0.05 of the pre-stop EMA. |
| Data | The trainer's startup log shows the restored `{epoch, cursor}`, equal to the checkpoint's. |
| Throughput | Within 10% of the previous session. |

**If any check fails, stop the session immediately.** Every minute costs quota. Reproduce the problem on CPU with the checkpoint.

### 6.4 Failure handling

| Symptom | Action |
|---|---|
| The session died | Rerun cells 1–8. Resume uses the newest complete Hub checkpoint. Log the incident. |
| NCCL hangs at init | Uncomment `NCCL_P2P_DISABLE=1` and restart. |
| OOM after resume | Check whether another process is holding the GPU; the kernel must not import CUDA torch. Restart the session. |
| Hub upload errors | Training continues and local checkpoints exist. Fix the token, then run `fetch`/`verify` before the session ends. |
| A loss spike that doesn't recover | Follow the Phase 7 rollback rule. |

---

## 7. Deliverables checklist

| Deliverable | Phase | Location | Verified by |
|---|---|---|---|
| Repo, packaging, strict configs, CI | P1 | root, `configs/`, `.github/` | P1-AC1–3 |
| Architecture spec and acceptance registry | P1 | `docs/` | P1-AC4 |
| Clean shards, tokenizer, data card, contamination report | P2 | Kaggle Dataset, `docs/data_card.md` | P2-AC1–7 |
| Model with HF parity | P3 | `src/edgelm/model/` | P3-AC1–8 |
| Resumable DDP trainer | P4 | `src/edgelm/training/`, `scripts/` | P4-AC1–10 |
| Throughput measurements and pilot report | P5 | `benchmarks/results/throughput_t4x2.json`, `experiments/scaling/` | P5-AC1–6 |
| Ablation report and decisions | P6 | `docs/ablation_report.md`, `ablations.json` | P6-AC1–5 |
| Final checkpoint and training log | P7 | HF private repo, `docs/training_log.md`, `pretrain_summary.json` | P7-AC1–6 |
| Evaluation and error analysis | P8 | `eval_100m.json`, `docs/evaluation_report.md`, `docs/error_analysis.md` | P8-AC1–5 |
| HF export, GGUF F16/Q8_0/Q4_K_M, parity and quantization report | P9 | `benchmarks/results/`, `experiments/quantization/` | P9-AC1–8 |
| Android app, profiling, offline proof | P10 | `android/`, `android_<device>.json`, screen recording | P10-AC1–7 |
| README, model card, blog outline, demo script, Hub release | P11 | root, `docs/`, HF Hub | P11-AC1–4 |

---

## 8. Release gate (all must be true before publishing to the HF Hub)

1. **Tests.** CI is green on the release tag. All `@llamacpp` tests pass locally at the pinned llama.cpp commit, and `check_llamacpp_pin.py` passes.
2. **Parity** on the **release artifacts themselves** (checked by SHA-256):
   - HF ↔ EdgeLM: P9-AC1.
   - Tokenizer: P9-AC3.
   - GGUF-F16 logits: P9-AC4.
   - PPL cross-check: P9-AC5.
3. **Data hygiene.**
   - The contamination report is published.
   - The test access log shows a single test evaluation.
   - No decision used test data.
4. **Honest docs.**
   - README and model card were rendered by `render_docs.py` with zero placeholders, and every number has a provenance entry.
   - Caveats are stated: single-seed ablations, proxy scale, the contamination caveat on any baseline, and the TDP-based energy upper bound.
5. **Offline proof.**
   - An airplane-mode recording exists.
   - The merged APK manifest has no `INTERNET` permission.
6. **Usability.**
   - `LlamaForCausalLM.from_pretrained(<repo>)` generates in a fresh environment.
   - The Hub GGUF runs with `llama-cli` at the pinned tag.
   - The Android build instructions in `docs/android.md` were followed once from a clean clone.
7. **Licensing.**
   - The TinyStories license is reproduced as stated on its dataset card.
   - llama.cpp (MIT) is attributed.
   - The code license (Apache-2.0) is present.
   - The model license is chosen to be compatible with the data license.
8. **Security and hygiene.**
   - No tokens in notebooks or the repo (Kaggle Secrets only). Run a secret scan on the repo.
   - The checkpoint repo stays private, or is deleted after release.
9. **Artifacts.**
   - The SHA-256 of every published file is listed in the model card and matches the Hub.
   - The ablation report, evaluation report, quantization report, training log and data card are all linked from the README.
