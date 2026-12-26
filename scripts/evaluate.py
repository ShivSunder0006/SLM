"""Phase 8 evaluation CLI: perplexity, generations, efficiency, scaling, determinism check.

Evaluate one checkpoint (the val run, or the one logged test run):

    python scripts/evaluate.py --ckpt <step dir or ckpt root> --data-dir <data_dir> \\
        --split test --protocols doc,llamacpp --gens --efficiency \\
        --out benchmarks/results/eval_100m.json [--baseline-hf roneneldan/TinyStories-33M]

- ``--split val`` scores val only. ``--split test`` scores val **and** test; before touching
  the test split it appends an entry to the test access log (``--access-log``) and refuses a
  second test evaluation of the same checkpoint (sha256 of ``model.safetensors``) unless
  ``--force-retest`` is given, which is logged too.
- Protocols: ``doc`` (per story, sliding window; val and test) and ``llamacpp`` (test.txt
  chunked like llama-perplexity; test only). See ``edgelm.evaluation.perplexity``.
- ``--gens``: the 50 prompts x (greedy + 3 sampled seeds), written to ``generations_<name>.json``
  next to ``--out``; the summary and that file's sha256 go into ``--out``. The val prompts are
  checked against the val split first, and in the test run no prompt may occur in a test story.
- ``--efficiency``: prefill and naive-decode tokens/s and peak memory on one device.
- ``--baseline-hf``: BPB of a Hugging Face causal LM on the same test stories (test run only).

Scaling (test PPL/BPB per checkpoint; reuses a checkpoint's logged test result if it has one):

    python scripts/evaluate.py --scaling --ckpt-list pilot=<dir>,100m=<dir> --data-dir <dir> \\
        --out benchmarks/results/scaling.json [--note "..."]

Determinism (P8-AC1): compare the shared sections of two result files:

    python scripts/evaluate.py --compare a.json b.json [--out report.json]

Settings are deterministic (seeded, deterministic algorithms, FP32 scoring by default); the
result records the environment, the git commit and sha256 of the checkpoint, data meta,
tokenizer and prompts.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import platform
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np

# Must be set before CUDA initializes, for deterministic cuBLAS.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

from edgelm.data.shards import open_shard, read_offsets  # noqa: E402
from edgelm.evaluation import efficiency as eff  # noqa: E402
from edgelm.evaluation.generation_eval import (  # noqa: E402
    run_generations,
    summarize,
    text_metrics,
)
from edgelm.evaluation.perplexity import (  # noqa: E402
    doc_level_nll,
    doc_text_bytes,
    hf_causal_lm_bpb,
    llamacpp_protocol_ppl,
    position_means,
    token_byte_lengths,
    worst_docs,
)
from edgelm.model.transformer import EdgeLMForCausalLM  # noqa: E402
from edgelm.model.weights_io import load_weights  # noqa: E402
from edgelm.training.checkpoint import (  # noqa: E402
    CONFIG_FILE,
    MODEL_FILE,
    file_sha256,
    find_latest_complete,
    git_commit,
    is_complete,
    read_ckpt_meta,
)
from edgelm.utils.config import config_hash, load_config  # noqa: E402

FORMAT_VERSION = 1
REPO = Path(__file__).resolve().parents[1]
DEFAULT_PROMPTS = REPO / "benchmarks/prompts/story_prompts.jsonl"
DEFAULT_ACCESS_LOG = REPO / "benchmarks/results/test_access_log.json"
DEFAULT_TRAINING_SUMMARY = REPO / "benchmarks/results/pretrain_summary.json"
SEED = 1234
VAL_PREFIX_TOKENS = 96  # tokens decoded from the start of each val story for the prompt check
# Keys whose values legitimately differ between two runs (P8-AC1 compares everything else).
VOLATILE_KEYS = frozenset({"timestamp_utc", "seconds"})
# Dotted paths that differ by design between the test run and a val rerun (or by location).
IGNORED_PATHS = frozenset(
    {"checkpoint.path", "settings.split", "settings.protocols", "prompts.prompts_in_test"}
)
COMPARED_SECTIONS = ("val", "generations", "prompts", "checkpoint", "settings")
SCALING_LABEL = "different token budgets: confounded"
BASELINE_LABEL = "baseline may have seen these stories in training: not a clean comparison"


class EvalError(RuntimeError):
    pass


# --------------------------------------------------------------------------- setup


def set_deterministic(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def now_utc() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def env_info(device: torch.device) -> dict:
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else None
    return {
        "device": str(device),
        "gpu": gpu,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "git_commit": git_commit(),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "seed": SEED,
    }


def resolve_ckpt(path: Path) -> Path:
    ckpt = path if is_complete(path) else find_latest_complete(path)
    if ckpt is None:
        raise EvalError(f"no complete checkpoint under {path}")
    return ckpt


def load_model(ckpt: Path, device: torch.device) -> tuple[EdgeLMForCausalLM, Any, dict]:
    cfg = load_config(ckpt / CONFIG_FILE)
    model = EdgeLMForCausalLM(cfg.model)
    load_weights(model, ckpt / MODEL_FILE)
    model.to(device).eval()
    meta = read_ckpt_meta(ckpt)
    info = {
        "step": meta.get("step"),
        "tokens_seen": meta.get("tokens_seen"),
        "sha256": file_sha256(ckpt / MODEL_FILE),
        "config_hash": config_hash(cfg),
        "n_params": sum(p.numel() for p in model.parameters()),
        "model": {
            k: getattr(cfg.model, k)
            for k in ("d_model", "n_layers", "n_heads", "n_kv_heads", "ffn_dim", "max_seq_len")
        },
    }
    return model, cfg, info


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def finite_or_none(x: float) -> float | None:
    return float(x) if math.isfinite(x) else None


# --------------------------------------------------------------------------- test access log


def read_access_log(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"format_version": 1, "entries": []}


def entries_for(log: dict, sha: str) -> list[dict]:
    return [e for e in log["entries"] if e["ckpt_sha256"] == sha]


def open_test_access(
    path: Path, name: str, ckpt: Path, info: dict, out: Path, force: bool, purpose: str
) -> int:
    """Append a ``started`` entry (refusing a repeat unless ``force``); return its index."""
    log = read_access_log(path)
    previous = entries_for(log, info["sha256"])
    if previous and not force:
        raise EvalError(
            f"the test split was already evaluated for this checkpoint (sha256 "
            f"{info['sha256'][:12]}..., {len(previous)} entr{'y' if len(previous) == 1 else 'ies'}"
            f" in {path}); pass --force-retest to evaluate it again (it will be logged)"
        )
    log["entries"].append(
        {
            "timestamp_utc": now_utc(),
            "name": name,
            "purpose": purpose,
            "ckpt": str(ckpt),
            "ckpt_step": info["step"],
            "ckpt_sha256": info["sha256"],
            "config_hash": info["config_hash"],
            "git_commit": git_commit(),
            "out": str(out),
            "forced": bool(previous),
            "status": "started",
            "metrics": None,
        }
    )
    write_json(path, log)
    return len(log["entries"]) - 1


def close_test_access(path: Path, index: int, status: str, metrics: dict | None) -> None:
    log = read_access_log(path)
    log["entries"][index]["status"] = status
    log["entries"][index]["metrics"] = metrics
    write_json(path, log)


# --------------------------------------------------------------------------- data


def load_split(data_dir: Path, cfg, split: str) -> tuple[np.ndarray, np.ndarray]:
    name = {"val": cfg.data.val_file, "test": cfg.data.test_file}[split]
    path = data_dir / name
    return open_shard(path), read_offsets(path)


def decode_doc(tok: Tokenizer, tokens: np.ndarray, offsets: np.ndarray, d: int) -> str:
    end = int(offsets[d + 1]) if d + 1 < len(offsets) else len(tokens)
    return tok.decode(np.asarray(tokens[int(offsets[d]) : end]).tolist(), skip_special_tokens=True)


def canon(text: str) -> str:
    return " ".join(text.lower().split())


def read_prompts(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    for r in rows:
        if set(r) != {"id", "source", "prompt"} or r["source"] not in ("handwritten", "val"):
            raise EvalError(f"bad prompt row {r}")
    if len({r["id"] for r in rows}) != len(rows):
        raise EvalError("prompt ids must be unique")
    return rows


def check_val_prompts(prompts: list[dict], tok: Tokenizer, data_dir: Path, cfg) -> dict:
    """Every ``val`` prompt must start a val story (decoded from the val shard)."""
    tokens, offsets = load_split(data_dir, cfg, "val")
    ends = np.append(offsets[1:], len(tokens))
    starts = [
        tok.decode(
            np.asarray(tokens[o : min(e, o + VAL_PREFIX_TOKENS)]).tolist(),
            skip_special_tokens=True,
        )
        for o, e in zip(offsets, ends, strict=True)
    ]
    val_prompts = [p for p in prompts if p["source"] == "val"]
    missing = [p["id"] for p in val_prompts if not any(s.startswith(p["prompt"]) for s in starts)]
    if missing:
        raise EvalError(f"val prompts that start no val story: {missing}")
    return {"n_val_prompts": len(val_prompts), "val_prompts_found_in_val": len(val_prompts)}


def check_test_overlap(prompts: list[dict], tok: Tokenizer, data_dir: Path, cfg) -> int:
    """Number of prompts occurring in a test story (lowercased, whitespace collapsed)."""
    tokens, offsets = load_split(data_dir, cfg, "test")
    stories = [canon(decode_doc(tok, tokens, offsets, d)) for d in range(len(offsets))]
    hits = [p["id"] for p in prompts if any(canon(p["prompt"]) in s for s in stories)]
    if hits:
        raise EvalError(f"prompts that occur in test stories: {hits}")
    return 0


# --------------------------------------------------------------------------- evaluation pieces


def eval_doc_split(model, tok, data_dir, cfg, split, args, device) -> dict:
    tokens, offsets = load_split(data_dir, cfg, split)
    byte_lens = token_byte_lengths(tok)
    nbytes = doc_text_bytes(tokens, offsets, byte_lens)
    t0 = _clock()
    r = doc_level_nll(
        model,
        tokens,
        offsets,
        nbytes,
        max_len=args.max_len,
        stride=args.stride,
        batch_size=args.batch_size,
        device=device,
        amp=args.amp,
        collect_positions=True,
    )
    seconds = _clock() - t0
    worst = worst_docs(r["per_doc_nll"], r["per_doc_targets"], args.n_worst)
    for w in worst:
        w["text"] = decode_doc(tok, tokens, offsets, w["doc"])
    means = position_means(r["position_nll_sum"], r["position_count"])
    return {
        "doc": {
            k: r[k]
            for k in ("ppl", "bpb", "nll_per_token", "nll_sum", "n_targets", "n_bytes", "n_docs")
        }
        | {"n_windows": r["n_windows"], "seconds": round(seconds, 1)},
        "per_position_loss": {
            "mean": [finite_or_none(x) for x in means],
            "count": r["position_count"].tolist(),
        },
        "worst_docs": worst,
    }


def eval_llamacpp(model, tok, data_dir, args, device) -> dict:
    text = (data_dir / "test.txt").read_text(encoding="utf-8")
    ids = np.asarray(tok.encode(text).ids, dtype=np.int64)  # BOS from the post-processor
    t0 = _clock()
    r = llamacpp_protocol_ppl(
        model, ids, n_ctx=args.max_len, device=device, batch_size=args.batch_size, amp=args.amp
    )
    r["seconds"] = round(_clock() - t0, 1)
    r["test_txt_sha256"] = file_sha256(data_dir / "test.txt")
    r["bos_in_ids"] = bool(ids[0] == 0)
    return r


def val_reference(tok, data_dir, cfg, n: int) -> dict:
    """Generation metrics on ``n`` real val stories, evenly spaced over the val split."""
    tokens, offsets = load_split(data_dir, cfg, "val")
    idx = np.unique(np.linspace(0, len(offsets) - 1, n).round().astype(int))
    ends = np.append(offsets[1:], len(tokens))
    texts = [decode_doc(tok, tokens, offsets, int(d)) for d in idx]
    n_tok = [int(ends[d] - offsets[d] - 1) for d in idx]  # story + EOS, as for generations
    return text_metrics(texts, n_tok, [True] * len(texts)) | {"docs": idx.tolist()}


def baseline_bpb(repo_id: str, tok, data_dir, cfg, device, batch_size: int) -> dict:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    hf_tok = AutoTokenizer.from_pretrained(repo_id)
    hf_model = AutoModelForCausalLM.from_pretrained(repo_id, torch_dtype=torch.float32).to(device)
    tokens, offsets = load_split(data_dir, cfg, "test")
    texts = [decode_doc(tok, tokens, offsets, d) for d in range(len(offsets))]
    t0 = _clock()
    r = hf_causal_lm_bpb(
        hf_model,
        hf_tok,
        texts,
        batch_size=batch_size,
        device=device,
        max_len=getattr(hf_model.config, "max_position_embeddings", None),
    )
    r.update(
        repo_id=repo_id,
        label=BASELINE_LABEL,
        n_params=sum(p.numel() for p in hf_model.parameters()),
        seconds=round(_clock() - t0, 1),
    )
    return r


def efficiency_section(model, device, args) -> dict:
    eff.reset_peak(device)
    pre = eff.prefill_tok_per_s(
        model, 1, args.max_len, iters=args.eff_iters, device=device, amp=args.eff_amp
    )
    ctx = model.config.max_seq_len
    dec = eff.naive_decode_tok_per_s(
        model,
        prompt_len=min(128, ctx - args.eff_decode_tokens),
        new_tokens=args.eff_decode_tokens,
        device=device,
        amp=args.eff_amp,
    )
    return {"prefill": pre, "naive_decode": dec, "peak_memory": eff.peak_mem_gb(device)}


def training_section(path: Path) -> dict | None:
    if not path.exists():
        return None
    s = json.loads(path.read_text(encoding="utf-8"))
    keep = ("tokens", "steps", "epochs", "gpu_hours", "mean_tok_s", "final_val_loss")
    out = {k: s.get(k) for k in keep}
    out["median_tok_s_by_session"] = [
        x.get("median_tok_s_after_compile") for x in s.get("sessions", [])
    ]
    out["source"] = "benchmarks/results/pretrain_summary.json (Phase 7, 2x T4 training)"
    return out


def _clock() -> float:
    import time

    return time.perf_counter()


# --------------------------------------------------------------------------- modes


def run_eval(args) -> dict:
    device = torch.device(args.device)
    set_deterministic()
    ckpt = resolve_ckpt(args.ckpt)
    model, cfg, info = load_model(ckpt, device)
    tok_dir = args.tokenizer_dir or args.data_dir / "tokenizer"
    tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
    name = args.name or args.out.stem.removeprefix("eval_")
    protocols = [p for p in args.protocols.split(",") if p]
    unknown = set(protocols) - {"doc", "llamacpp"}
    if unknown:
        raise EvalError(f"unknown protocols {sorted(unknown)}")

    result: dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "name": name,
        "timestamp_utc": now_utc(),
        "env": env_info(device),
        "checkpoint": {"path": str(ckpt), **info},
        "data": {
            "meta_sha256": file_sha256(args.data_dir / cfg.data.meta_file),
            "tokenizer_sha256": file_sha256(tok_dir / "tokenizer.json"),
        },
        "settings": {
            "split": args.split,
            "protocols": protocols,
            "max_len": args.max_len,
            "stride": args.stride,
            "batch_size": args.batch_size,
            "amp": args.amp,
            "n_worst": args.n_worst,
        },
    }

    prompts = None
    if args.gens:
        prompts = read_prompts(args.prompts)
        result["prompts"] = {
            "file": args.prompts.name,
            "sha256": file_sha256(args.prompts),
            "n": len(prompts),
            "n_handwritten": sum(p["source"] == "handwritten" for p in prompts),
            "n_val": sum(p["source"] == "val" for p in prompts),
        } | check_val_prompts(prompts, tok, args.data_dir, cfg)

    if "doc" in protocols:
        result["val"] = eval_doc_split(model, tok, args.data_dir, cfg, "val", args, device)
        print(f"[eval] val doc: {json.dumps(result['val']['doc'])}", flush=True)

    if args.split == "test" and "llamacpp" in protocols:
        # Checked before the access log is opened, so a missing file cannot use up the test run.
        if not (args.data_dir / "test.txt").is_file():
            raise EvalError(f"the llamacpp protocol needs {args.data_dir / 'test.txt'}")

    if args.split == "test":
        access_index = open_test_access(
            args.access_log, name, ckpt, info, args.out, args.force_retest, "evaluate"
        )
        try:
            test: dict[str, Any] = {}
            if prompts is not None:
                result["prompts"]["prompts_in_test"] = check_test_overlap(
                    prompts, tok, args.data_dir, cfg
                )
            if "doc" in protocols:
                test |= eval_doc_split(model, tok, args.data_dir, cfg, "test", args, device)
                print(f"[eval] test doc: {json.dumps(test['doc'])}", flush=True)
            if "llamacpp" in protocols:
                test["llamacpp"] = eval_llamacpp(model, tok, args.data_dir, args, device)
                print(f"[eval] test llamacpp: {json.dumps(test['llamacpp'])}", flush=True)
            result["test"] = test
            # Save the test numbers now: a later failure (generations, efficiency, a dead
            # session) must not lose them or leave the one test entry "started".
            write_json(args.out, result | {"status": "partial: test done, later sections not"})
        except BaseException:
            close_test_access(args.access_log, access_index, "failed", None)
            raise
        close_test_access(
            args.access_log,
            access_index,
            "completed",
            {
                "test_doc_ppl": test.get("doc", {}).get("ppl"),
                "test_doc_bpb": test.get("doc", {}).get("bpb"),
                "test_llamacpp_ppl": test.get("llamacpp", {}).get("ppl"),
            },
        )
        if args.baseline_hf:
            try:
                result["baseline"] = baseline_bpb(
                    args.baseline_hf, tok, args.data_dir, cfg, device, args.batch_size
                )
            except Exception as e:  # optional: record the failure, keep the run
                result["baseline"] = {"repo_id": args.baseline_hf, "error": repr(e)}
            print(f"[eval] baseline: {json.dumps(result['baseline'])}", flush=True)

    if args.gens:
        t0 = _clock()
        gens = run_generations(
            model,
            tok,
            prompts,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            max_new_tokens=args.max_new_tokens,
            device=device,
            progress=lambda i, n: (
                print(f"[eval] generation {i}/{n}", flush=True) if i % 25 == 0 else None
            ),
        )
        settings = {
            "modes": ["greedy", "sampled seed 0", "sampled seed 1", "sampled seed 2"],
            "temperature": args.temperature,
            "top_k": args.top_k,
            "top_p": args.top_p,
            "max_new_tokens": args.max_new_tokens,
            "sample_seed_rule": "seed * 1_000_000 + prompt index",
            "dtype": "fp32",
        }
        gens_path = args.gens_out or args.out.with_name(f"generations_{name}.json")
        write_json(gens_path, {"settings": settings, "generations": gens})
        result["generations"] = {
            "file": gens_path.name,
            "sha256": file_sha256(gens_path),
            "settings": settings,
            "summary": summarize(gens),
            "val_reference": val_reference(tok, args.data_dir, cfg, args.n_reference),
            "seconds": round(_clock() - t0, 1),
        }

    if args.efficiency:
        result["efficiency"] = efficiency_section(model, device, args)
        result["training"] = training_section(args.training_summary)

    result["status"] = "complete"
    write_json(args.out, result)
    print(f"[eval] wrote {args.out}")
    return result


def run_scaling(args) -> dict:
    device = torch.device(args.device)
    set_deterministic()
    tok_dir = args.tokenizer_dir or args.data_dir / "tokenizer"
    tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
    points = []
    for item in args.ckpt_list.split(","):
        label, _, path = item.partition("=")
        ckpt = resolve_ckpt(Path(path))
        model, cfg, info = load_model(ckpt, device)
        done = [
            e
            for e in entries_for(read_access_log(args.access_log), info["sha256"])
            if e["status"] == "completed" and (e.get("metrics") or {}).get("test_doc_ppl")
        ]
        point = {
            "name": label,
            "n_params": info["n_params"],
            "tokens_seen": info["tokens_seen"],
            "step": info["step"],
            "ckpt_sha256": info["sha256"],
            "model": info["model"],
        }
        if done:
            m = done[-1]["metrics"]
            point |= {
                "test_ppl": m["test_doc_ppl"],
                "test_bpb": m["test_doc_bpb"],
                "source": f"test_access_log ({done[-1]['out']})",
            }
        else:
            idx = open_test_access(
                args.access_log, label, ckpt, info, args.out, args.force_retest, "scaling"
            )
            try:
                r = eval_doc_split(model, tok, args.data_dir, cfg, "test", args, device)["doc"]
            except BaseException:
                close_test_access(args.access_log, idx, "failed", None)
                raise
            close_test_access(
                args.access_log,
                idx,
                "completed",
                {"test_doc_ppl": r["ppl"], "test_doc_bpb": r["bpb"], "test_llamacpp_ppl": None},
            )
            point |= {"test_ppl": r["ppl"], "test_bpb": r["bpb"], "source": "evaluated"}
        points.append(point)
        print(f"[scaling] {json.dumps(point)}", flush=True)
        del model
    result = {
        "format_version": FORMAT_VERSION,
        "timestamp_utc": now_utc(),
        "env": env_info(device),
        "label": SCALING_LABEL,
        "protocol": "doc (per story, sliding window 512/256), test split",
        "points": sorted(points, key=lambda p: p["n_params"]),
        "notes": args.note or [],
    }
    write_json(args.out, result)
    print(f"[scaling] wrote {args.out}")
    return result


def _diff(a: Any, b: Any, path: str, out: list[str]) -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in VOLATILE_KEYS or f"{path}.{k}" in IGNORED_PATHS:
                continue
            if k not in a or k not in b:
                out.append(f"{path}.{k}: present in only one file")
            else:
                _diff(a[k], b[k], f"{path}.{k}", out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: list lengths {len(a)} != {len(b)}")
        for i, (x, y) in enumerate(zip(a, b, strict=False)):
            _diff(x, y, f"{path}[{i}]", out)
    elif a != b:
        out.append(f"{path}: {a!r} != {b!r}")


def compare_results(a: dict, b: dict, sections=COMPARED_SECTIONS) -> dict:
    """Differences between two result files over the sections both contain (volatile keys out)."""
    shared = [s for s in sections if s in a and s in b]
    missing = [s for s in sections if (s in a) != (s in b)]
    diffs: list[str] = []
    for s in shared:
        _diff(a[s], b[s], s, diffs)
    return {
        "identical": not diffs and not missing,
        "compared_sections": shared,
        "sections_in_one_file_only": missing,
        "ignored_keys": sorted(VOLATILE_KEYS),
        "ignored_paths": sorted(IGNORED_PATHS),
        "n_differences": len(diffs),
        "differences": diffs[:50],
    }


# --------------------------------------------------------------------------- CLI


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--ckpt", type=Path)
    p.add_argument("--data-dir", type=Path)
    p.add_argument("--tokenizer-dir", type=Path)
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--protocols", default="doc")
    p.add_argument("--gens", action="store_true")
    p.add_argument("--efficiency", action="store_true")
    p.add_argument("--out", type=Path)
    p.add_argument("--name", help="result name (default: --out stem without 'eval_')")
    p.add_argument("--gens-out", type=Path)
    p.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    p.add_argument("--access-log", type=Path, default=DEFAULT_ACCESS_LOG)
    p.add_argument("--force-retest", action="store_true")
    p.add_argument("--training-summary", type=Path, default=DEFAULT_TRAINING_SUMMARY)
    p.add_argument("--baseline-hf", help="HF causal LM repo for the optional BPB baseline")
    p.add_argument("--max-len", type=int, default=512)
    p.add_argument("--stride", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--amp", choices=("fp32", "fp16"), default="fp32")
    p.add_argument("--n-worst", type=int, default=20)
    p.add_argument("--n-reference", type=int, default=150)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--max-new-tokens", type=int, default=300)
    p.add_argument("--eff-amp", choices=("fp32", "fp16"), default="fp16")
    p.add_argument("--eff-iters", type=int, default=20)
    p.add_argument("--eff-decode-tokens", type=int, default=128)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--scaling", action="store_true")
    p.add_argument("--ckpt-list", help="for --scaling: name=path,name=path")
    p.add_argument("--note", action="append", help="for --scaling: a note (repeatable)")
    p.add_argument("--compare", nargs=2, type=Path, metavar=("A", "B"))
    args = p.parse_args(argv)
    if args.compare:
        return args
    if args.out is None or args.data_dir is None:
        p.error("--out and --data-dir are required")
    if args.scaling:
        if not args.ckpt_list:
            p.error("--scaling needs --ckpt-list")
    elif args.ckpt is None:
        p.error("--ckpt is required")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.compare:
            a, b = (json.loads(p.read_text(encoding="utf-8")) for p in args.compare)
            report = compare_results(a, b) | {"files": [str(p) for p in args.compare]}
            print(json.dumps(report, indent=2))
            if args.out:
                write_json(args.out, report)
            return 0 if report["identical"] else 1
        if args.scaling:
            run_scaling(args)
        else:
            run_eval(args)
    except EvalError as e:
        print(f"[eval] error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
