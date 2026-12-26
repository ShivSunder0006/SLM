"""Phase 9 Part B on step_8170: parity, quantization quality, game agreement, CPU benchmark.

    python benchmarks/llamacpp_bench.py --ckpt build/ckpt_100m/step_8170 \\
        --data-dir data/full --work build/partb --sections parity,quant,ppl,gens,game,bench

Runs in edgelm-dev with the pinned build (ADR-024). Sections and outputs:

- parity: P9-AC2 GGUF metadata, P9-AC3 tokenizer parity (first 2,000 test stories + stress
  strings, BOS included), P9-AC4 F16 logits (16 test sequences x 128 tokens vs EdgeLM with
  FP16-rounded weights, FP32 compute); P9-AC1 comes from ``export_hf.json`` in ``--work``.
  -> benchmarks/results/export_parity.json
- quant: Q8_0 and Q4_K_M with ``scripts/quantize_all.sh`` -> benchmarks/results/quant_files.json
- ppl: ``llama-perplexity -c 512`` on test.txt; F16 with ``--kl-divergence-base``, then each
  quant with ``--kl-divergence`` (PPL, mean KLD, same top p). P9-AC5 compares F16 with the
  PyTorch llama.cpp-protocol PPL from Phase 8 (``eval_100m.json``).
- gens: greedy, up to 300 new tokens, on the 50 Phase 8 prompts per format; distinct-1/2/3,
  mean rep-4 and tokens until the output first differs from F16.
- game: P9-AC9 (ADR-023) on the 87-triple pool: does each format pick the same winner as
  PyTorch FP32 under relative scoring (s - s0), and the mean |Δ log-odds|.
  ppl + gens + game -> benchmarks/results/quant_quality.json (merged, sections kept)
- bench: ``llama-bench -p 128 -n 128 -t 4,8 -r 5 -o json`` per format
  -> benchmarks/results/cpu_bench.json

The test split is read here as the roadmap's Phase 9 plan says (llama-perplexity, tokenizer
parity); no model selection or decision uses it.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
BIN = REPO / "build/llamacpp/bin"
RESULTS = REPO / "benchmarks/results"
FORMATS = ("F16", "Q8_0", "Q4_K_M")
STRESS = [
    "Once upon a time, there was a girl.",
    "It's 3 o'clock.  Two  spaces\nand a newline.",
    "Numbers: 12345 and 3.14!  0.5 1,000 2026",
    'Tom said, "I\'m here."\n\nThe end.',
    " leading space",
    "trailing space ",
    "tabs\tand\t\ttabs",
    "\n\n\nthree newlines first",
    "don't won't they're we'll I'd you've",
    "Ünïcödé café naïve — “quotes” …",
]
AC5_MAX_REL = 0.005  # |PPL_PyTorch - PPL_GGUF-F16| / PPL_PyTorch
AC9_MIN_AGREE = 0.98
THREADS = os.cpu_count() or 8


def sh(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw)


def env_info() -> dict:
    import torch

    from edgelm.training.checkpoint import git_commit

    cpu = "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
        mem_kb = next(
            int(x.split()[1])
            for x in Path("/proc/meminfo").read_text().splitlines()
            if x.startswith("MemTotal")
        )
    except (OSError, StopIteration):
        mem_kb = None
    pin = subprocess.run(
        [sys.executable, str(REPO / "scripts/check_llamacpp_pin.py")],
        capture_output=True,
        text=True,
    )
    return {
        "where": "edgelm-dev Docker container on WSL2 (ADR-024), not native Windows",
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "ram_gib_visible": round(mem_kb / 2**20, 1) if mem_kb else None,
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "git_commit": git_commit(),
        "llama_cpp": json.loads(pin.stdout),
    }


def merge_json(path: Path, key: str, value) -> None:
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    data[key] = value
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def test_stories(data_dir: Path) -> list[str]:
    return (data_dir / "test.txt").read_text(encoding="utf-8").split("\n\n")


def gguf_paths(work: Path) -> dict[str, Path]:
    return {
        "F16": work / "edgelm-100m-f16.gguf",
        "Q8_0": work / "edgelm-100m-q8_0.gguf",
        "Q4_K_M": work / "edgelm-100m-q4_k_m.gguf",
    }


# ----------------------------------------------------------------------------------- parity


def llama_tokenize(gguf: Path, text: str) -> list[int]:
    out = subprocess.run(
        [str(BIN / "llama-tokenize"), "-m", str(gguf), "--stdin", "--ids", "--log-disable"],
        input=text, capture_output=True, text=True, check=True,
    )  # fmt: skip
    return json.loads(out.stdout.strip().splitlines()[-1])


def section_parity(args, tok, work: Path) -> dict:
    from edgelm.export.gguf_checks import check_metadata, read_gguf_metadata
    from edgelm.export.logit_parity import compare, llamacpp_logits, torch_logits_fp16_weights
    from edgelm.export.to_hf import load_edgelm
    from edgelm.utils.config import load_config

    f16 = gguf_paths(work)["F16"]
    cfg = load_config(args.ckpt / "config.yaml").model
    meta = read_gguf_metadata(f16)
    meta_errs = check_metadata(meta, cfg)

    stories = test_stories(args.data_dir)[: args.n_tok_stories]
    texts = stories + STRESS
    with ThreadPoolExecutor(max_workers=THREADS) as ex:
        got = list(ex.map(lambda t: llama_tokenize(f16, t), texts))
    mism = [i for i, (g, t) in enumerate(zip(got, texts, strict=True)) if g != tok.encode(t).ids]
    n_story_mism = sum(i < len(stories) for i in mism)

    seqs = [
        ids for ids in (tok.encode(s).ids for s in test_stories(args.data_dir)) if len(ids) >= 128
    ]
    toks = np.array([s[:128] for s in seqs[:16]], dtype=np.int64)
    ref = torch_logits_fp16_weights(load_edgelm(args.ckpt), toks)
    f16_cmp = compare(ref, llamacpp_logits(f16, toks, threads=THREADS))
    f16_cmp["reference_logit_std"] = float(ref.std())
    f16_cmp["data"] = "first 16 test stories with >= 128 tokens, first 128 tokens each (BOS first)"

    hf = json.loads((work / "export_hf.json").read_text(encoding="utf-8"))
    src = (REPO / "scripts/convert_with_edgelm_pretok.py").read_text(encoding="utf-8")
    pinned_hash = re.search(r'^EDGELM_PRETOK_HASH = "([0-9a-f]+)"', src, re.M)[1]

    res = {
        "env": env_info(),
        "checkpoint_sha256": hf["checkpoint_sha256"],
        "P9-AC1": {
            "hf_parity_max_abs": hf["hf_parity_max_abs"],
            "tolerance": hf["tolerance"],
            "pass": hf["P9-AC1"],
        },  # fmt: skip
        "pretok": {"chkhsh": pinned_hash, "mapped_to": "gpt-2"},
        "P9-AC2": {
            "errors": meta_errs,
            "pass": not meta_errs,
            "metadata": {k: v for k, v in meta.items() if k != "__tensors__"},
        },  # fmt: skip
        "P9-AC3": {
            "n_stories": len(stories),
            "n_stress": len(STRESS),
            "story_mismatches": n_story_mism,
            "stress_mismatches": len(mism) - n_story_mism,
            "mismatch_indices": mism[:20],
            "bos_included": True,
            "pass": not mism,
        },
        "P9-AC4": f16_cmp,
    }
    (RESULTS / "export_parity.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


# -------------------------------------------------------------------------------------- ppl


def parse_ppl(log: str) -> dict:
    out: dict = {}
    m = re.search(r"Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)", log)
    if m:
        out["ppl"], out["ppl_err"] = float(m[1]), float(m[2])
    m = re.search(r"Mean PPL\(Q\)\s*:\s*([\d.]+)\s*±\s*([\d.]+)", log)
    if m:
        out["ppl"], out["ppl_err"] = float(m[1]), float(m[2])
    for key, pat in (
        ("mean_kld", r"Mean\s+KLD:\s*([\d.eE+-]+)\s*±\s*([\d.eE+-]+)"),
        ("same_top_p_pct", r"Same top p:\s*([\d.]+)\s*±\s*([\d.]+)\s*%"),
        ("ppl_base", r"Mean PPL\(base\)\s*:\s*([\d.]+)\s*±\s*([\d.]+)"),
    ):
        m = re.search(pat, log)
        if m:
            out[key], out[key + "_err"] = float(m[1]), float(m[2])
    m = re.search(r"calculating perplexity over (\d+) chunks", log)
    if m:
        out["n_chunks"] = int(m[1])
    return out


def section_ppl(args, work: Path) -> dict:
    paths = gguf_paths(work)
    base = Path(args.kld_base)
    common = ["-f", str(args.data_dir / "test.txt"), "-c", "512", "-b", "512", "-t", str(THREADS)]
    res: dict = {"settings": {"ctx": 512, "batch": 512, "threads": THREADS, "file": "test.txt"}}
    for fmt in FORMATS:
        extra = ["--kl-divergence-base", str(base)] if fmt == "F16" else [
            "--kl-divergence-base", str(base), "--kl-divergence"]  # fmt: skip
        r = subprocess.run([str(BIN / "llama-perplexity"), "-m", str(paths[fmt]), *common, *extra],
                           capture_output=True, text=True)  # fmt: skip
        log = r.stdout + r.stderr
        (work / f"ppl_{fmt}.log").write_text(log, encoding="utf-8")
        if r.returncode != 0:
            raise RuntimeError(f"llama-perplexity failed for {fmt}; see {work}/ppl_{fmt}.log")
        res[fmt] = parse_ppl(log)
        print(fmt, res[fmt], flush=True)
    base.unlink(missing_ok=True)
    phase8 = json.loads((RESULTS / "eval_100m.json").read_text(encoding="utf-8"))["test"][
        "llamacpp"
    ]
    rel = abs(phase8["ppl"] - res["F16"]["ppl"]) / phase8["ppl"]
    res["P9-AC5"] = {
        "pytorch_llamacpp_protocol_ppl": phase8["ppl"],
        "pytorch_n_chunks": phase8["n_chunks"],
        "gguf_f16_ppl": res["F16"]["ppl"],
        "gguf_f16_n_chunks": res["F16"].get("n_chunks"),
        "rel_diff": rel,
        "max_rel": AC5_MAX_REL,
        "pass": rel <= AC5_MAX_REL,
    }
    for fmt in ("Q8_0", "Q4_K_M"):
        res[fmt]["delta_ppl_vs_f16"] = res[fmt]["ppl"] - res["F16"]["ppl"]
    merge_json(RESULTS / "quant_quality.json", "perplexity", res)
    return res


# ------------------------------------------------------------------------------------- gens


def section_gens(args, tok, work: Path) -> dict:
    from edgelm.evaluation.diversity import distinct_n, rep_n
    from edgelm.export.logit_parity import run_tool

    prompts = [
        json.loads(x)
        for x in (REPO / "benchmarks/prompts/story_prompts.jsonl").read_text("utf-8").splitlines()
    ]
    seqs = [tok.encode(p["prompt"]).ids for p in prompts]
    gens = {f: run_tool("greedy", p, seqs, threads=THREADS, max_new=300)
            for f, p in gguf_paths(work).items()}  # fmt: skip
    res: dict = {"settings": {"decoding": "greedy (argmax, first max on ties)", "max_new": 300,
                              "n_prompts": len(prompts), "stop": "after EOS (id 1)"}}  # fmt: skip
    for fmt, g in gens.items():
        texts = [tok.decode([t for t in x if t != 1]) for x in g]
        row = {
            "distinct_1": distinct_n(texts, 1),
            "distinct_2": distinct_n(texts, 2),
            "distinct_3": distinct_n(texts, 3),
            "mean_rep_4": float(np.mean([rep_n(t, 4) for t in texts])),
            "mean_tokens": float(np.mean([len(x) for x in g])),
            "eos_rate": float(np.mean([bool(x) and x[-1] == 1 for x in g])),
        }
        if fmt != "F16":
            div = []
            for a, b in zip(gens["F16"], g, strict=True):
                common = min(len(a), len(b))
                k = next((i for i in range(common) if a[i] != b[i]), common)
                div.append(k)  # first differing token; the shorter length if one is a prefix
            row["mean_tokens_until_divergence_vs_f16"] = float(np.mean(div))
            row["identical_to_f16"] = int(sum(a == b for a, b in zip(gens["F16"], g, strict=True)))
        res[fmt] = row
        print(fmt, row, flush=True)
    (work / "generations.json").write_text(
        json.dumps({f: [tok.decode(x) for x in g] for f, g in gens.items()}, indent=1),
        encoding="utf-8",
    )
    merge_json(RESULTS / "quant_quality.json", "generations", res)
    return res


# ------------------------------------------------------------------------------------- game


def section_game(args, tok, work: Path) -> dict:
    import torch

    from edgelm.evaluation.steering import TransformerScorer, contexts_for, target_id
    from edgelm.export.logit_parity import llamacpp_last_logits
    from edgelm.export.to_hf import load_edgelm

    pool = [json.loads(x) for x in (REPO / "benchmarks/steering/game_pool.jsonl")
            .read_text("utf-8").splitlines()]  # fmt: skip
    ctx, pairs, owner = [], [], []
    for t, r in enumerate(pool):
        ab = (target_id(tok, r["a"]), target_id(tok, r["b"]))
        for kind, _, text in contexts_for(r):
            ctx.append(tok.encode(text).ids)
            pairs.append(ab)
            owner.append((t, kind))
    ia = np.array([a for a, _ in pairs])
    ib = np.array([b for _, b in pairs])

    torch.manual_seed(0)
    lp = TransformerScorer(load_edgelm(args.ckpt), "cpu", 32)(ctx, pairs)
    scores = {"FP32": lp[:, 0] - lp[:, 1]}
    for fmt, path in gguf_paths(work).items():
        lg = llamacpp_last_logits(path, ctx, threads=THREADS).astype(np.float64)
        r = np.arange(len(ctx))
        scores[fmt] = lg[r, ia] - lg[r, ib]  # log-softmax differences equal logit differences

    def relative(s):
        s0 = {}
        for i, (t, kind) in enumerate(owner):
            if kind == "none":
                s0[t] = s[i]
        keep = [i for i, (_, kind) in enumerate(owner) if kind != "none"]
        return np.array([s[i] - s0[owner[i][0]] for i in keep])

    ref_rel = relative(scores["FP32"])
    res: dict = {"n_triples": len(pool), "n_contexts_scored": len(ref_rel),
                 "rule": "winner = sign of the relative score s - s0 (ADR-023)",
                 "min_agreement": AC9_MIN_AGREE}  # fmt: skip
    stored = json.loads((RESULTS / "relative_scoring.json").read_text("utf-8"))
    res["pool_sha256"] = stored["pool_sha256"]
    for fmt in FORMATS:
        q_rel = relative(scores[fmt])
        res[fmt] = {
            "winner_agreement": float(np.mean(np.sign(q_rel) == np.sign(ref_rel))),
            "mean_abs_delta_log_odds": float(np.mean(np.abs(scores[fmt] - scores["FP32"]))),
            "max_abs_delta_log_odds": float(np.max(np.abs(scores[fmt] - scores["FP32"]))),
        }
        res[fmt]["pass"] = res[fmt]["winner_agreement"] >= AC9_MIN_AGREE
        print(fmt, res[fmt], flush=True)
    res["P9-AC9"] = all(res[f]["pass"] for f in ("Q8_0", "Q4_K_M"))
    merge_json(RESULTS / "quant_quality.json", "game_P9_AC9", res)
    return res


# ------------------------------------------------------------------------------------ bench


def section_bench(args, work: Path) -> dict:
    res: dict = {"env": env_info(), "settings": "-p 128 -n 128 -t 4,8 -r 5 -o json", "runs": {}}
    for fmt, path in gguf_paths(work).items():
        out = sh([str(BIN / "llama-bench"), "-m", str(path), "-p", "128", "-n", "128",
                  "-t", "4,8", "-r", "5", "-o", "json"])  # fmt: skip
        rows = json.loads(out.stdout)
        res["runs"][fmt] = [
            {k: r.get(k) for k in ("n_threads", "n_prompt", "n_gen", "avg_ts", "stddev_ts",
                                   "model_size", "model_type", "build_commit", "cpu_info")}
            for r in rows
        ]  # fmt: skip
        print(fmt, [(r["n_threads"], r["n_prompt"], r["n_gen"], round(r["avg_ts"], 1))
                    for r in rows], flush=True)  # fmt: skip
    n_cells = sum(len(v) for v in res["runs"].values())
    res["P9-AC7"] = {"formats": len(res["runs"]), "rows": n_cells, "pass": n_cells == 3 * 2 * 2}
    (RESULTS / "cpu_bench.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--sections", default="parity,quant,ppl,gens,game,bench")
    p.add_argument("--n-tok-stories", type=int, default=2000)
    p.add_argument("--kld-base", default="/tmp/edgelm_f16_kld_base.bin")
    args = p.parse_args(argv)
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(args.data_dir / "tokenizer/tokenizer.json"))
    sections = args.sections.split(",")
    if "parity" in sections:
        section_parity(args, tok, args.work)
    if "quant" in sections:
        sh(["bash", str(REPO / "scripts/quantize_all.sh"), str(gguf_paths(args.work)["F16"]),
            str(RESULTS / "quant_files.json")])  # fmt: skip
    if "ppl" in sections:
        section_ppl(args, args.work)
    if "gens" in sections:
        section_gens(args, tok, args.work)
    if "game" in sections:
        section_game(args, tok, args.work)
    if "bench" in sections:
        section_bench(args, args.work)
    if "quant" in sections or "ppl" in sections:
        files = json.loads((RESULTS / "quant_files.json").read_text("utf-8"))
        merge_json(RESULTS / "quant_quality.json", "files", files)
    return 0


if __name__ == "__main__":
    sys.exit(main())
