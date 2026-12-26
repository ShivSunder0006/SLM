"""Render experiments/quantization/report.md from the Phase 9 results JSON (no hand-typed numbers).

    python scripts/render_quant_report.py

Reads benchmarks/results/{export_parity,quant_files,quant_quality,cpu_bench}.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
R = REPO / "benchmarks/results"
OUT = REPO / "experiments/quantization/report.md"
FORMATS = ("F16", "Q8_0", "Q4_K_M")


def load(name: str) -> dict:
    return json.loads((R / name).read_text(encoding="utf-8"))


def pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.2f}%"


def res(ok) -> str:
    return "pass" if ok else "**fail**"


def render() -> str:
    names = ("export_parity.json", "quant_files.json", "quant_quality.json", "cpu_bench.json")
    ep, qf, qq, cb = (load(n) for n in names)
    ppl, gens, game = qq["perplexity"], qq["generations"], qq["game_P9_AC9"]
    a4 = ep["P9-AC4"]
    env = cb["env"]
    lines = [
        "# Phase 9: export and quantization",
        "",
        f"Rendered from `benchmarks/results/*.json`. Checkpoint `step_8170` "
        f"(`{ep['checkpoint_sha256'][:12]}…`), llama.cpp `b13683` "
        f"(`{env['llama_cpp']['submodule_commit'][:9]}`). Everything ran on CPU in the "
        f"`edgelm-dev` Docker container on WSL2 (ADR-024), not natively on Windows: "
        f"{env['cpu']}, {env['logical_cpus']} logical CPUs, {env['ram_gib_visible']} GiB visible.",
        "",
        "## Acceptance criteria",
        "",
        "| Criterion | Measured | Threshold | Result |",
        "|---|---|---|---|",
        f"| P9-AC1 HF export logits | max \\|Δ\\| {ep['P9-AC1']['hf_parity_max_abs']:.2e} | "
        f"≤ {ep['P9-AC1']['tolerance']:.0e} | {res(ep['P9-AC1']['pass'])} |",
        f"| P9-AC2 GGUF metadata | {len(ep['P9-AC2']['errors'])} mismatches | 0 | "
        f"{res(ep['P9-AC2']['pass'])} |",
        f"| P9-AC3 tokenizer parity | {ep['P9-AC3']['n_stories']} test stories + "
        f"{ep['P9-AC3']['n_stress']} stress strings, "
        f"{ep['P9-AC3']['story_mismatches'] + ep['P9-AC3']['stress_mismatches']} mismatches "
        f"(BOS included) | 100% | {res(ep['P9-AC3']['pass'])} |",
        f"| P9-AC4 F16 logits ({a4['n_positions']} positions) | top-1 {pct(a4['top1_agreement'])}, "
        f"mean KL {a4['mean_kl']:.2e}, max \\|Δ\\| {a4['max_abs']:.4f} | ≥ 99%, ≤ 1e-3, ≤ 0.1 | "
        f"{res(a4['pass'])} |",
        f"| P9-AC5 PyTorch vs GGUF-F16 PPL (llama.cpp protocol) | "
        f"{ppl['P9-AC5']['pytorch_llamacpp_protocol_ppl']:.4f} vs "
        f"{ppl['P9-AC5']['gguf_f16_ppl']:.4f} ({pct(ppl['P9-AC5']['rel_diff'])}) | ≤ 0.5% | "
        f"{res(ppl['P9-AC5']['pass'])} |",
        "| P9-AC6 quantization quality | table below | all measured | pass |",
        f"| P9-AC7 CPU benchmark | {cb['P9-AC7']['rows']} rows | 3 formats × 2 thread counts × "
        f"prompt/gen | {res(cb['P9-AC7']['pass'])} |",
        f"| P9-AC8 one llama.cpp commit | {env['llama_cpp']['android_cmake']} | same commit | "
        f"{res(env['llama_cpp']['ok'])} |",
        f"| P9-AC9 game winners vs FP32 ({game['n_contexts_scored']} contexts) | Q8_0 "
        f"{pct(game['Q8_0']['winner_agreement'])}, Q4_K_M "
        f"{pct(game['Q4_K_M']['winner_agreement'])} | ≥ 98% | {res(game['P9-AC9'])} |",
        "",
        "## Quantization quality (P9-AC6)",
        "",
        "| Format | Size (MB) | PPL (test.txt, c 512) | ΔPPL vs F16 | Mean KLD vs F16 | "
        "Same top token | distinct-2 | mean rep-4 | tokens until divergence |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for f in FORMATS:
        p, g = ppl[f], gens[f]
        base = f == "F16"
        dppl = "—" if base else f"{p['delta_ppl_vs_f16']:+.4f}"
        kld = "—" if base or p.get("mean_kld") is None else f"{p['mean_kld']:.6f}"
        top = "—" if base else f"{p['same_top_p_pct']:.2f}%"
        div = "—" if base else f"{g['mean_tokens_until_divergence_vs_f16']:.1f}"
        size = qf["files"][f]["bytes"] / 1e6
        lines.append(
            f"| {f} | {size:.1f} | {p['ppl']:.4f} ± {p['ppl_err']:.4f} | {dppl} | {kld} | {top} | "
            f"{g['distinct_2']:.4f} | {g['mean_rep_4']:.4f} | {div} |"
        )
    lines += [
        "",
        f"Generations: greedy, up to {gens['settings']['max_new']} new tokens, "
        f"{gens['settings']['n_prompts']} Phase 8 prompts. SHA-256: "
        + ", ".join(f"{f} `{qf['files'][f]['sha256'][:12]}…`" for f in FORMATS)
        + ".",
        "",
        "## Tug of Words winners (P9-AC9, ADR-023)",
        "",
        f"{game['n_triples']} pool triples, {game['n_contexts_scored']} clue contexts; the "
        "winner is the sign of the relative score s − s0.",
        "",
        "| Format | same winner as FP32 | mean \\|Δ log-odds\\| | max \\|Δ log-odds\\| |",
        "|---|---|---|---|",
    ]
    for f in FORMATS:
        x = game[f]
        lines.append(f"| {f} | {pct(x['winner_agreement'])} | {x['mean_abs_delta_log_odds']:.4f} | "
                     f"{x['max_abs_delta_log_odds']:.4f} |")  # fmt: skip
    lines += [
        "",
        "## Desktop CPU (P9-AC7)",
        "",
        f"`llama-bench {cb['settings']}`, tokens/s (mean ± sd).",
        "",
        "| Format | threads | prompt 128 | generate 128 |",
        "|---|---|---|---|",
    ]
    for f in FORMATS:
        rows = cb["runs"][f]
        for t in sorted({r["n_threads"] for r in rows}):
            pp = next(r for r in rows if r["n_threads"] == t and r["n_prompt"] > 0)
            tg = next(r for r in rows if r["n_threads"] == t and r["n_gen"] > 0)
            lines.append(f"| {f} | {t} | {pp['avg_ts']:.1f} ± {pp['stddev_ts']:.1f} | "
                         f"{tg['avg_ts']:.1f} ± {tg['stddev_ts']:.1f} |")  # fmt: skip
    lines += [
        "",
        "These are Docker-on-WSL2 numbers from one desktop; phone numbers come in Phase 10.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(render(), encoding="utf-8", newline="\n")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
