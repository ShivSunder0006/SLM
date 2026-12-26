"""Render the Phase 8 reports from the result JSON (no number is typed by hand).

Step 1, after the Kaggle eval run: write the error-analysis tagging sheet (the 60 samples):

    python scripts/render_eval_reports.py tag-sheet \\
        --gens benchmarks/results/generations_100m.json \\
        --out experiments/error_analysis/samples_to_tag.json

Step 2: fill ``experiments/error_analysis/tags.json`` (one entry per sample id, see ``TAXONOMY``),
then render:

    python scripts/render_eval_reports.py render

which writes ``docs/evaluation_report.md``, ``docs/error_analysis.md``,
``experiments/scaling/scaling_report.md`` and the plots, from ``eval_100m.json``,
``generations_100m.json``, ``scaling.json``, ``eval_determinism.json``, ``test_access_log.json``
and the tags file. Missing optional inputs (scaling, determinism, baseline) are reported as
missing, never filled in.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "benchmarks/results"

# Error-analysis taxonomy (roadmap §Phase 8 step 9).
TAXONOMY = {
    "name_inconsistency": "Name or entity inconsistency: a character's name, kind or role changes.",
    "repetition_loop": "Repetition loop: a phrase or sentence repeats beyond what the story needs.",
    "logical_contradiction": "Logical contradiction: an event contradicts an earlier fact.",
    "grammar_error": "Grammar error: an ungrammatical sentence (agreement, missing words, etc.).",
    "no_eos_abrupt_end": "No EOS or abrupt end: the 300-token limit was hit, or the story stops "
    "mid-thought.",
    "prompt_ignored": "Prompt ignored: the continuation does not follow from the prompt.",
}
N_TAGGED = 60
N_SEED0 = 50  # all prompts at sampled seed 0, then the first 10 prompts at seed 1
EXAMPLES_PER_CATEGORY = 3
EXCERPT_CHARS = 500


# --------------------------------------------------------------------------- helpers


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_opt(path: Path) -> Any | None:
    return load(path) if path.exists() else None


def f(x: float | None, nd: int = 4) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{x:,.{nd}f}"


def n(x: int | None) -> str:
    return "n/a" if x is None else f"{x:,}"


def rel(path: Path, start: Path) -> str:
    import os

    return os.path.relpath(path, start).replace("\\", "/")


def excerpt(text: str, k: int = EXCERPT_CHARS) -> str:
    t = " ".join(text.split())
    return t if len(t) <= k else t[: k - 3].rstrip() + "..."


def sample_id(g: dict) -> str:
    return f"{g['prompt_id']}/s{g['seed']}"


def tagged_samples(gens: list[dict]) -> list[dict]:
    """The 60 samples to tag: sampled seed 0 for every prompt, then seed 1 for the first 10."""
    s0 = [g for g in gens if g["mode"] == "sampled" and g["seed"] == 0]
    s1 = [g for g in gens if g["mode"] == "sampled" and g["seed"] == 1]
    picked = s0[:N_SEED0] + s1[: N_TAGGED - min(len(s0), N_SEED0)]
    if len(picked) < N_TAGGED:
        raise SystemExit(f"only {len(picked)} sampled generations, need {N_TAGGED}")
    return picked


def auto_flags(g: dict) -> dict:
    from edgelm.evaluation.diversity import rep_n

    return {"hit_eos": g["hit_eos"], "n_tokens": g["n_tokens"], "rep_4": rep_n(g["text"], 4)}


# --------------------------------------------------------------------------- tag sheet


def cmd_tag_sheet(args) -> int:
    gens = load(args.gens)["generations"]
    prompts = {
        p["id"]: p["prompt"]
        for p in map(json.loads, args.prompts.read_text(encoding="utf-8").splitlines())
    }
    sheet = {
        "taxonomy": TAXONOMY,
        "selection": "sampled seed 0 for all 50 prompts, then sampled seed 1 for prompts 1-10",
        "samples": [
            {
                "id": sample_id(g),
                "prompt": prompts[g["prompt_id"]],
                "text": g["text"],
                **auto_flags(g),
            }
            for g in tagged_samples(gens)
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(sheet, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out} ({len(sheet['samples'])} samples)")
    return 0


def validate_tags(tags: dict, samples: list[dict]) -> dict[str, dict]:
    ids = [sample_id(g) for g in samples]
    got = tags["samples"]
    if sorted(got) != sorted(ids):
        missing, extra = set(ids) - set(got), set(got) - set(ids)
        raise SystemExit(
            f"tags must cover exactly the {N_TAGGED} samples: missing "
            f"{sorted(missing)}, extra {sorted(extra)}"
        )
    by_id = {sample_id(g): g for g in samples}
    for sid, t in got.items():
        bad = set(t["tags"]) - set(TAXONOMY)
        if bad:
            raise SystemExit(f"{sid}: unknown tags {sorted(bad)}")
        if not by_id[sid]["hit_eos"] and "no_eos_abrupt_end" not in t["tags"]:
            raise SystemExit(f"{sid}: no EOS was generated, so it must be tagged no_eos_abrupt_end")
    return got


# --------------------------------------------------------------------------- plots


def plot_per_position(ev: dict, split: str, out: Path, min_count: int = 30) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pp = ev[split]["per_position_loss"]
    xs = [
        i
        for i, (m, c) in enumerate(zip(pp["mean"], pp["count"], strict=True))
        if m is not None and c >= min_count
    ]
    ys = [pp["mean"][i] for i in xs]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(xs, ys, lw=1)
    ax.set_xlabel("position in story (tokens of context - 1)")
    ax.set_ylabel("mean next-token loss (nats)")
    ax.set_title(
        f"Per-position loss, {split} split, doc protocol (positions with >= {min_count} stories)"
    )
    ax.grid(alpha=0.3)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_scaling(sc: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pts = sc["points"]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([p["n_params"] for p in pts], [p["test_bpb"] for p in pts], "o-")
    for p in pts:
        ax.annotate(
            f"{p['name']}\n{p['tokens_seen'] / 1e6:,.0f}M tokens",
            (p["n_params"], p["test_bpb"]),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8,
        )
    ax.set_xscale("log")
    ax.set_xlabel("parameters")
    ax.set_ylabel("test bits per byte (doc protocol)")
    ax.set_title(f"Scaling: {sc['label']}")
    ax.grid(alpha=0.3)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


# --------------------------------------------------------------------------- reports


def render_evaluation(ev, sc, det, log, docs_dir: Path) -> str:
    ck, env, st = ev["checkpoint"], ev["env"], ev["settings"]
    val, test = ev.get("val", {}), ev.get("test", {})
    lines = [
        "# EdgeLM-100M evaluation report (Phase 8)",
        "",
        f"Rendered by `scripts/render_eval_reports.py` from `benchmarks/results/eval_"
        f"{ev['name']}.json`; every number below comes from that file or the files it names.",
        "",
        "## Setup",
        "",
        "| Item | Value |",
        "|---|---|",
        f"| Checkpoint | step {n(ck['step'])}, {n(ck['tokens_seen'])} tokens, "
        f"{n(ck['n_params'])} params |",
        f"| Checkpoint sha256 | `{ck['sha256']}` |",
        f"| Config hash | `{ck['config_hash']}` |",
        f"| Evaluated | {ev['timestamp_utc']} on {env['gpu'] or env['device']}, torch "
        f"{env['torch']}, commit `{(env['git_commit'] or 'unknown')[:12]}` |",
        f"| Data meta sha256 | `{ev['data']['meta_sha256']}` |",
        f"| Tokenizer sha256 | `{ev['data']['tokenizer_sha256']}` |",
        f"| Scoring | {st['amp'].upper()}, context {st['max_len']}, sliding-window stride "
        f"{st['stride']} |",
        "",
        "## Perplexity and bits per byte",
        "",
        "Doc protocol: each story `[BOS] story [EOS]` scored on its own; BOS is never a target, "
        "EOS always is; BPB divides the total NLL (in bits) by the UTF-8 bytes of the story text. "
        "The llama.cpp protocol mirrors `llama-perplexity` at the pinned tag (test.txt, chunks of "
        f"{st['max_len']}, second half of each chunk scored), so its PPL is not comparable with "
        "the doc protocol's.",
        "",
        "| Split | Protocol | PPL | BPB | NLL/token | Targets | Bytes |",
        "|---|---|---|---|---|---|---|",
    ]
    for split, d in (("val", val), ("test", test)):
        if "doc" in d:
            x = d["doc"]
            lines.append(
                f"| {split} | doc | {f(x['ppl'])} | {f(x['bpb'])} | "
                f"{f(x['nll_per_token'])} | {n(x['n_targets'])} | {n(x['n_bytes'])} |"
            )
    if "llamacpp" in test:
        x = test["llamacpp"]
        lines.append(
            f"| test | llamacpp | {f(x['ppl'])} | n/a | {f(x['nll_per_token'])} | "
            f"{n(x['n_scored'])} | n/a |"
        )
    entries = [e for e in log["entries"] if e["ckpt_sha256"] == ck["sha256"]] if log else []
    lines += [
        "",
        f"Test-set access: {len(entries)} logged evaluation(s) of this checkpoint in "
        "`benchmarks/results/test_access_log.json`"
        + (
            f" ({', '.join(e['timestamp_utc'] + ' ' + e['status'] for e in entries)})."
            if entries
            else "."
        ),
        "Every earlier decision (Phases 5-7) used the val split.",
        "",
    ]
    if "baseline" in ev:
        b = ev["baseline"]
        lines += ["### Baseline (optional)", ""]
        if "error" in b:
            lines.append(f"`{b['repo_id']}` could not be evaluated: `{b['error']}`.")
        else:
            lines += [
                f"**{b['label']}.**",
                "",
                "| Model | Params | Test BPB | Texts | Bytes |",
                "|---|---|---|---|---|",
                f"| `{b['repo_id']}` (own tokenizer) | {n(b['n_params'])} | {f(b['bpb'])} | "
                f"{n(b['n_texts'])} | {n(b['n_bytes'])} |",
                f"| EdgeLM-100M (doc protocol) | {n(ck['n_params'])} | "
                f"{f(test.get('doc', {}).get('bpb'))} | {n(test.get('doc', {}).get('n_docs'))} | "
                f"{n(test.get('doc', {}).get('n_bytes'))} |",
            ]
        lines.append("")

    g = ev.get("generations")
    if g:
        s = g["settings"]
        lines += [
            "## Generations",
            "",
            f"{ev['prompts']['n']} prompts ({ev['prompts']['n_handwritten']} handwritten, "
            f"{ev['prompts']['n_val']} first sentences of val stories; none occurs in a test "
            "story). Greedy, plus sampling at temperature "
            f"{s['temperature']}, top-k {s['top_k']}, top-p {s['top_p']} with seeds 0, 1, 2; at "
            f"most {s['max_new_tokens']} new tokens, stopping at EOS. Texts: "
            f"`benchmarks/results/{g['file']}`.",
            "",
            "| Set | Texts | distinct-1 | distinct-2 | distinct-3 | rep-4 (mean) | EOS rate | "
            "Mean tokens |",
            "|---|---|---|---|---|---|---|---|",
        ]
        rows = list(g["summary"].items()) + [("val reference (real stories)", g["val_reference"])]
        for k, m in rows:
            lines.append(
                f"| {k} | {m['n']} | {f(m['distinct_1'])} | {f(m['distinct_2'])} | "
                f"{f(m['distinct_3'])} | {f(m['rep_4_mean'])} | {f(m['eos_rate'], 3)} | "
                f"{f(m['mean_tokens'], 1)} |"
            )
        lines += [
            "",
            "Corpus-level distinct-n falls as a set grows, so compare sets of the same size: "
            "`sampled_all` (150 texts) with the val reference (150 whole stories); the "
            "generations are continuations after a one-sentence prompt.",
            "",
        ]

    e = ev.get("efficiency")
    if e:
        pre, dec, mem = e["prefill"], e["naive_decode"], e["peak_memory"]
        lines += [
            "## Efficiency (one GPU)",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Prefill, batch {pre['batch']}, context {pre['seq_len']}, {pre['amp']} | "
            f"{f(pre['tok_per_s'], 0)} tok/s ({f(pre['ms_per_pass'], 2)} ms per pass) |",
            f"| Naive decode (no KV cache), {dec['amp']}, prompt {dec['prompt_len']} | "
            f"{f(dec['tok_per_s'], 1)} tok/s, **not representative** of deployment decode |",
            f"| Peak memory (allocated / reserved) | {f(mem['allocated_gb'], 2)} / "
            f"{f(mem['reserved_gb'], 2)} GB |",
        ]
        t = ev.get("training")
        if t:
            lines.append(
                f"| Training (Phase 7, 2x T4) | {f(t['mean_tok_s'], 0)} tok/s mean, "
                f"{n(t['tokens'])} tokens, {f(t['gpu_hours'], 2)} GPU-h |"
            )
        lines.append("")

    lines += [
        "## Reading these numbers",
        "",
        "- **Doc protocol vs the Phase 7 full-val loss.** Phase 7's full-val number came from "
        "`scripts/eval_val_loss.py`, which scores packed 512-token chunks cut without regard to "
        "story boundaries, so many targets have little or cross-story context. The doc protocol "
        "scores every story from its own BOS in FP32. The two are different protocols and their "
        "numbers are not comparable.",
        "- **llama.cpp protocol vs doc protocol.** `test.txt` joins the stories with blank lines "
        "and no BOS/EOS between them, a layout the model never saw in training, and chunks cut "
        "across story boundaries. Its higher PPL is expected; it exists to match the GGUF model "
        "in Phase 9 with the same tool, not to be compared with the doc protocol.",
        "- **Baseline.** Besides possibly having seen these stories, the baseline was trained on "
        "the original TinyStories release, a different mix from the GPT-4-only V2 used here, so "
        "the comparison is not clean in either direction.",
        "- **Peak memory.** The efficiency section runs after the batched perplexity scoring; "
        "resetting the peak statistics does not release memory the caching allocator already "
        "holds, so *reserved* reflects that earlier scoring. *Allocated* is the measure of what "
        "the prefill and decode benchmarks needed.",
        "",
        "## Scaling",
        "",
    ]
    if sc:
        lines.append(f"See `experiments/scaling/scaling_report.md` (**{sc['label']}**).")
    else:
        lines.append("`benchmarks/results/scaling.json` is missing.")
    lines += ["", "## Determinism (P8-AC1)", ""]
    if det:
        lines.append(
            f"A second run reproduced the shared sections ({', '.join(det['compared_sections'])})"
            + (" exactly" if det["identical"] else f" with {det['n_differences']} differences")
            + f", ignoring {', '.join(det['ignored_keys'] + det['ignored_paths'])}. Report: "
            "`benchmarks/results/eval_determinism.json`."
        )
    else:
        lines.append("`benchmarks/results/eval_determinism.json` is missing.")
    lines += ["", "Error analysis: [error_analysis.md](error_analysis.md).", ""]
    return "\n".join(lines)


def render_error_analysis(ev, gens, tags, prompts, plot_path: Path, docs_dir: Path) -> str:
    samples = tagged_samples(gens)
    got = validate_tags(tags, samples)
    by_id = {sample_id(g): g for g in samples}
    counts = {k: sum(k in t["tags"] for t in got.values()) for k in TAXONOMY}
    clean = sum(not t["tags"] for t in got.values())
    split = "test" if "test" in ev else "val"
    pp = ev[split]["per_position_loss"]
    lines = [
        "# EdgeLM-100M error analysis (Phase 8)",
        "",
        f"Rendered by `scripts/render_eval_reports.py` from `benchmarks/results/eval_{ev['name']}"
        f".json`, `{ev['generations']['file']}` and `experiments/error_analysis/tags.json`.",
        "",
        "## Tagged generations",
        "",
        f"{N_TAGGED} sampled generations (temperature {gens_settings(ev)}): seed 0 for all 50 "
        "prompts, then seed 1 for the first 10 prompts. "
        f"Tagger: {tags['tagger']}. A sample can have several tags or none. "
        "`no_eos_abrupt_end` is required whenever generation hit the token limit (checked).",
        "",
        "| Category | Definition | Samples | Share |",
        "|---|---|---|---|",
    ]
    for k, d in TAXONOMY.items():
        lines.append(f"| `{k}` | {d} | {counts[k]} | {counts[k] / N_TAGGED:.0%} |")
    lines += [f"| (none) | No error found | {clean} | {clean / N_TAGGED:.0%} |", ""]
    for k in TAXONOMY:
        ex = [sid for sid, t in got.items() if k in t["tags"]][:EXAMPLES_PER_CATEGORY]
        lines += [f"### `{k}`", ""]
        if not ex:
            lines += ["No sample was tagged with this category.", ""]
            continue
        if len(ex) < EXAMPLES_PER_CATEGORY:
            lines += [f"Only {len(ex)} sample(s) had this tag; all are shown.", ""]
        for sid in ex:
            g = by_id[sid]
            lines += [
                f'- **{sid}**: prompt "{prompts[g["prompt_id"]]}"',
                f"  - Note: {got[sid].get('note') or '(none)'}",
                f"  - Text ({g['n_tokens']} tokens, EOS {'yes' if g['hit_eos'] else 'no'}): "
                f"{excerpt(g['text'])}",
            ]
        lines.append("")
    marks = [0, 15, 63, 127, 255, 511]
    lines += [
        "## Per-position loss",
        "",
        f"![per-position loss]({rel(plot_path, docs_dir)})",
        "",
        f"Mean next-token loss by position in the story ({split} split, doc protocol, each "
        "story's first 512 tokens).",
        "",
        "| Position | " + " | ".join(str(m) for m in marks) + " |",
        "|---|" + "---|" * len(marks),
        "| Mean loss | "
        + " | ".join(f(pp["mean"][m], 3) if m < len(pp["mean"]) else "n/a" for m in marks)
        + " |",
        "| Stories | "
        + " | ".join(n(pp["count"][m]) if m < len(pp["count"]) else "n/a" for m in marks)
        + " |",
        "",
        f"## The {len(ev[split]['worst_docs'])} worst {split} stories by per-token NLL",
        "",
        "| Rank | Doc | NLL/token | Targets | Start of story |",
        "|---|---|---|---|---|",
    ]
    for i, w in enumerate(ev[split]["worst_docs"], 1):
        lines.append(
            f"| {i} | {w['doc']} | {f(w['nll_per_token'], 3)} | {w['n_targets']} | "
            f"{excerpt(w['text'], 120).replace('|', '/')} |"
        )
    notes = tags.get("worst_docs_notes")
    lines += ["", "Observations: " + (notes or "none recorded."), ""]
    return "\n".join(lines)


def gens_settings(ev: dict) -> str:
    s = ev["generations"]["settings"]
    return f"{s['temperature']}, top-k {s['top_k']}, top-p {s['top_p']}"


def render_scaling(sc: dict, plot_path: Path, out_dir: Path) -> str:
    lines = [
        "# Scaling comparison (Phase 8)",
        "",
        f"**{sc['label']}.** The models were trained for different numbers of tokens, so the "
        "differences mix model size with training budget.",
        "",
        f"Protocol: {sc['protocol']}. Rendered from `benchmarks/results/scaling.json`.",
        "",
        "| Model | Params | Shape (d, L, H, KV, ffn) | Tokens seen | Test PPL | Test BPB "
        "| Source |",
        "|---|---|---|---|---|---|---|",
    ]
    for p in sc["points"]:
        m = p["model"]
        shape = (
            f"{m['d_model']}, {m['n_layers']}, {m['n_heads']}, {m['n_kv_heads']}, {m['ffn_dim']}"
        )
        lines.append(
            f"| {p['name']} | {n(p['n_params'])} | {shape} | {n(p['tokens_seen'])} | "
            f"{f(p['test_ppl'])} | {f(p['test_bpb'])} | {p['source']} |"
        )
    lines += ["", f"![scaling]({rel(plot_path, out_dir)})", ""]
    if sc.get("notes"):
        lines += ["Notes:", ""] + [f"- {x}" for x in sc["notes"]] + [""]
    return "\n".join(lines)


def cmd_render(args) -> int:
    ev = load(args.eval)
    gens = load(args.gens)["generations"]
    sc = load_opt(args.scaling)
    det = load_opt(args.determinism)
    log = load_opt(args.access_log)
    tags = load(args.tags)
    prompts = {
        p["id"]: p["prompt"]
        for p in map(json.loads, args.prompts.read_text(encoding="utf-8").splitlines())
    }
    docs = args.docs_dir
    pp_png = args.error_dir / "per_position_loss.png"
    plot_per_position(ev, "test" if "test" in ev else "val", pp_png)
    outputs = {
        docs / "evaluation_report.md": render_evaluation(ev, sc, det, log, docs),
        docs / "error_analysis.md": render_error_analysis(ev, gens, tags, prompts, pp_png, docs),
    }
    if sc:
        sc_png = args.scaling_dir / "scaling.png"
        plot_scaling(sc, sc_png)
        outputs[args.scaling_dir / "scaling_report.md"] = render_scaling(
            sc, sc_png, args.scaling_dir
        )
    for path, text in outputs.items():
        if "[TO MEASURE]" in text:
            raise SystemExit(f"{path} would contain a placeholder")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"wrote {path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tag-sheet")
    t.add_argument("--gens", type=Path, default=RES / "generations_100m.json")
    t.add_argument("--prompts", type=Path, default=REPO / "benchmarks/prompts/story_prompts.jsonl")
    t.add_argument(
        "--out", type=Path, default=REPO / "experiments/error_analysis/samples_to_tag.json"
    )
    r = sub.add_parser("render")
    r.add_argument("--eval", type=Path, default=RES / "eval_100m.json")
    r.add_argument("--gens", type=Path, default=RES / "generations_100m.json")
    r.add_argument("--scaling", type=Path, default=RES / "scaling.json")
    r.add_argument("--determinism", type=Path, default=RES / "eval_determinism.json")
    r.add_argument("--access-log", type=Path, default=RES / "test_access_log.json")
    r.add_argument("--tags", type=Path, default=REPO / "experiments/error_analysis/tags.json")
    r.add_argument("--prompts", type=Path, default=REPO / "benchmarks/prompts/story_prompts.jsonl")
    r.add_argument("--docs-dir", type=Path, default=REPO / "docs")
    r.add_argument("--error-dir", type=Path, default=REPO / "experiments/error_analysis")
    r.add_argument("--scaling-dir", type=Path, default=REPO / "experiments/scaling")
    args = p.parse_args(argv)
    return cmd_tag_sheet(args) if args.cmd == "tag-sheet" else cmd_render(args)


if __name__ == "__main__":
    sys.exit(main())
