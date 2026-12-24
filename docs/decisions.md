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

**Result** (fill in from the session; these are not measured yet):

| Field | Value |
|---|---|
| Date | [TO MEASURE] |
| Kaggle Python version | [TO MEASURE] |
| Kaggle torch version | [TO MEASURE] |
| CUDA / cuDNN | [TO MEASURE] |
| GPUs reported | [TO MEASURE] |
| Free disk at `/kaggle/working` | [TO MEASURE] |
| Session wall time | [TO MEASURE] |
| Quota consumed | [TO MEASURE] |
| Accounting: per session-hour or per GPU-hour? | [TO MEASURE] |

**Decision.** Pending the measurement. If T4 ×2 is charged at 2×, re-plan around a single T4
(roadmap Phase 1, "Risks and fallbacks").
