"""Phase 6: turn the ablation runs' metrics.jsonl files into ablations.json, a report and plots.

Usage::

    python experiments/ablations/analyze.py --runs-dir <dir with gqa/ mha/ untied/ lr*/> \
        --out-json benchmarks/results/ablations.json --out-md docs/ablation_report.md \
        --plots-dir experiments/ablations/plots [--data-meta <phase2 meta>] [--run-status runs.json]

Every number in the Markdown report is read from the JSON written in the same call, and the
decision rules are the pre-registered ones (roadmap Phase 6, ADR-018). Only val data is used.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import statistics
from pathlib import Path
from typing import Any

from edgelm.model.param_count import analytic_param_count
from edgelm.utils.config import load_config

REPO = Path(__file__).resolve().parents[2]

# name -> (config file, overrides, kind). The names are the run directories the notebook writes.
RUNS: dict[str, tuple[str, list[str], str]] = {
    "gqa": ("configs/ablation_proxy_gqa.yaml", [], "proxy"),
    "mha": ("configs/ablation_proxy_mha.yaml", [], "proxy"),
    "untied": ("configs/ablation_proxy_untied.yaml", [], "proxy"),
    "lr3e-4": ("configs/ablation_lrprobe_100m.yaml", ["train.lr_peak=3.0e-4"], "lr_probe"),
    "lr6e-4": ("configs/ablation_lrprobe_100m.yaml", ["train.lr_peak=6.0e-4"], "lr_probe"),
    "lr1.2e-3": ("configs/ablation_lrprobe_100m.yaml", ["train.lr_peak=1.2e-3"], "lr_probe"),
}
FULL_CONFIG = "configs/edgelm_100m.yaml"

# Pre-registered thresholds (roadmap Phase 6, step 5; ADR-018 for the warmup window).
RULES: dict[str, float] = {
    "mha_margin_nats": 0.02,  # switch to MHA only if it wins by more than this
    "untied_margin_nats": 0.03,  # untie only if it wins by more than this
    "lr_high_margin_nats": 0.05,  # 1e-3 only if 1.2e-3 beats 6e-4 by more than this
    "spike_nats": 0.5,  # unstable: train loss above its EMA by more than this
    "min_loss_scale": 1.0,  # unstable: loss scale below this
    "grad_norm_ratio": 10.0,  # unstable: max grad norm above this x its median
    "ema_decay": 0.98,
    "final_val_evals": 3,  # final val = mean of the last this-many evals
    "context_p95_max": 512,  # keep the context length if val p95 doc length <= this
}
LR_DEFAULT, LR_LOW, LR_HIGH = 6.0e-4, 3.0e-4, 1.0e-3
MHA_FALLBACK = {"n_layers": 13, "n_kv_heads": 12}  # 98,324,736 params tied (CLAUDE.md)


# ----------------------------------------------------------------------------- metrics parsing


def read_jsonl(path: Path) -> list[dict]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:  # a line cut off by a killed process
                continue
    return out


def _last_per_step(records: list[dict], key: str, exclude: str | None = None) -> list[dict]:
    """Records holding ``key`` (not ``exclude``), last occurrence per step, in step order."""
    by_step: dict[int, dict] = {}
    for r in records:
        if key in r and (exclude is None or exclude not in r) and r.get(key) is not None:
            by_step[int(r["step"])] = r
    return [by_step[s] for s in sorted(by_step)]


def train_records(records: list[dict]) -> list[dict]:
    return _last_per_step(records, "loss")


def val_records(records: list[dict]) -> list[dict]:
    return _last_per_step(records, "val_loss", exclude="loss")


def ema_spikes(values: list[float], decay: float) -> tuple[float, int | None]:
    """Largest ``value[t] - ema[t-1]`` and its index, EMA ``e = decay·e + (1-decay)·v``."""
    worst, at, ema = -math.inf, None, None
    for t, v in enumerate(values):
        if ema is not None and v - ema > worst:
            worst, at = v - ema, t
        ema = v if ema is None else decay * ema + (1 - decay) * v
    return (worst if at is not None else 0.0), at


def _finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)


def instability(train: list[dict], warmup_steps: int, rules: dict[str, float]) -> dict[str, Any]:
    """The three instability signals, over the steps after warmup (ADR-018)."""
    window = [r for r in train if r["step"] > warmup_steps]
    losses = [r["loss"] for r in window if _finite(r["loss"])]
    spike, at = ema_spikes(losses, rules["ema_decay"])
    spike_step = window[at]["step"] if at is not None else None
    scales = [r["loss_scale"] for r in window if _finite(r.get("loss_scale"))]
    norms = [r["grad_norm"] for r in window if _finite(r.get("grad_norm"))]
    nonfinite_loss = sum(1 for r in window if not _finite(r["loss"]))
    p50 = statistics.median(norms) if norms else None
    gmax = max(norms) if norms else None
    min_scale = min(scales) if scales else None
    reasons = []
    if spike > rules["spike_nats"]:
        reasons.append("spike")
    if min_scale is not None and min_scale < rules["min_loss_scale"]:
        reasons.append("loss_scale")
    if p50 and gmax is not None and gmax > rules["grad_norm_ratio"] * p50:
        reasons.append("grad_norm")
    if nonfinite_loss:
        reasons.append("nonfinite_loss")
    if not window:
        reasons.append("no_steps_after_warmup")
    return {
        "window_first_step": window[0]["step"] if window else None,
        "window_steps": len(window),
        "max_spike_nats": spike,
        "max_spike_step": spike_step,
        "min_loss_scale": min_scale,
        "grad_norm_p50": p50,
        "grad_norm_max": gmax,
        "grad_norm_ratio": (gmax / p50) if p50 else None,
        "n_nonfinite_grad_norm": sum(1 for r in window if not _finite(r.get("grad_norm"))),
        "n_nonfinite_loss": nonfinite_loss,
        "unstable": bool(reasons),
        "unstable_reasons": reasons,
    }


def flops_per_token(model_cfg, seq_len: int) -> int:
    """``6 N + 12 L d T`` with the lm_head counted once, tied or not.

    The embedding lookup costs no matmul FLOPs and the lm_head matmul runs in both cases, so tied
    and untied models have the same FLOPs per token (roadmap Phase 6)."""
    p = analytic_param_count(model_cfg)
    n = p["total"] - p["lm_head_extra"]
    return 6 * n + 12 * model_cfg.n_layers * model_cfg.d_model * seq_len


def summarize_run(name: str, run_dir: Path, status: dict | None = None) -> dict[str, Any]:
    cfg_file, overrides, kind = RUNS[name]
    cfg = load_config(REPO / cfg_file, overrides)
    params = analytic_param_count(cfg.model)
    world = 2
    tokens_per_step = cfg.train.micro_batch_size * cfg.train.grad_accum_steps * cfg.data.seq_len
    out: dict[str, Any] = {
        "name": name,
        "kind": kind,
        "config": cfg_file,
        "overrides": overrides,
        "lr_peak": cfg.train.lr_peak,
        "warmup_steps": cfg.train.warmup_steps,
        "seed": cfg.train.seed,
        "total_tokens_config": cfg.train.total_tokens,
        "params": params["total"],
        "embedding_params": params["embedding"],
        "embedding_share": params["embedding"] / params["total"],
        "flops_per_token": flops_per_token(cfg.model, cfg.data.seq_len),
        "n_layers": cfg.model.n_layers,
        "n_kv_heads": cfg.model.n_kv_heads,
        "tie_embeddings": cfg.model.tie_embeddings,
        "run_status": status,
    }
    metrics = run_dir / "metrics.jsonl"
    if not metrics.is_file():
        out.update({"status": "missing"})
        return out
    records = read_jsonl(metrics)
    starts = [r for r in records if r.get("event") == "start"]
    stops = [r for r in records if r.get("event") == "stop"]
    train, val = train_records(records), val_records(records)
    total_steps = starts[-1]["total_steps"] if starts else None
    tps = starts[-1].get("tokens_per_step") if starts else world * tokens_per_step
    last_step = train[-1]["step"] if train else 0
    complete = bool(stops) and stops[-1].get("reason") == "done" and last_step == total_steps
    n_final = int(RULES["final_val_evals"])
    tail = [r["val_loss"] for r in val[-n_final:]]
    t0 = starts[0]["time"] if starts else (records[0]["time"] if records else None)
    t_end = records[-1]["time"] if records else None
    t_rates = [r["tok_per_s"] for r in train if r["step"] > 10 and _finite(r.get("tok_per_s"))]
    out.update(
        {
            "status": "complete" if complete else "incomplete",
            "stop_reason": stops[-1].get("reason") if stops else None,
            "total_steps": total_steps,
            "final_step": last_step,
            "tokens_per_step": tps,
            "tokens": train[-1].get("tokens_seen") if train else 0,
            "n_restarts": max(len(starts) - 1, 0),
            "final_val": sum(tail) / len(tail) if len(tail) == n_final else None,
            "final_val_steps": [r["step"] for r in val[-n_final:]],
            "val_curve": [
                {
                    "step": r["step"],
                    "tokens": r["step"] * tps,
                    "hours": (r["time"] - t0) / 3600 if t0 is not None else None,
                    "val_loss": r["val_loss"],
                }
                for r in val
            ],
            "train_curve": [{"step": r["step"], "loss": r["loss"]} for r in train],
            "wall_clock_s": (t_end - t0) if t0 is not None and t_end is not None else None,
            "mean_tok_per_s": sum(t_rates) / len(t_rates) if t_rates else None,
            "max_mem_gb": max((r.get("max_mem_gb") or 0.0) for r in train) if train else None,
            "skipped_steps": train[-1].get("skipped_steps") if train else None,
            "lr_peak_logged": max((r["lr"] for r in train if _finite(r.get("lr"))), default=None),
            "stability": instability(train, cfg.train.warmup_steps, RULES),
        }
    )
    return out


# ----------------------------------------------------------------------------- decisions


def _usable(run: dict | None) -> bool:
    return bool(run) and run.get("status") == "complete" and run.get("final_val") is not None


def decide(runs: dict[str, dict], rules: dict[str, float] = RULES) -> dict[str, dict]:
    """Apply the pre-registered rules. Missing or incomplete runs keep the default."""
    g, m, u = runs.get("gqa"), runs.get("mha"), runs.get("untied")
    dec: dict[str, dict] = {}

    if _usable(g) and _usable(m):
        diff = g["final_val"] - m["final_val"]  # > 0: MHA is better
        switch = m["final_val"] < g["final_val"] - rules["mha_margin_nats"]
        dec["attention"] = {
            "choice": "mha" if switch else "gqa",
            "evidence": True,
            "gqa_final_val": g["final_val"],
            "mha_final_val": m["final_val"],
            "mha_advantage_nats": diff,
            "threshold_nats": rules["mha_margin_nats"],
            "detectable": switch or g["final_val"] < m["final_val"] - rules["mha_margin_nats"],
        }
    else:
        dec["attention"] = {
            "choice": "gqa",
            "evidence": False,
            "threshold_nats": rules["mha_margin_nats"],
        }

    if _usable(g) and _usable(u):
        diff = g["final_val"] - u["final_val"]  # > 0: untied is better
        untie = u["final_val"] < g["final_val"] - rules["untied_margin_nats"]
        dec["embeddings"] = {
            "choice": "untied" if untie else "tied",
            "evidence": True,
            "tied_final_val": g["final_val"],
            "untied_final_val": u["final_val"],
            "untied_advantage_nats": diff,
            "threshold_nats": rules["untied_margin_nats"],
            "detectable": untie or g["final_val"] < u["final_val"] - rules["untied_margin_nats"],
        }
    else:
        dec["embeddings"] = {
            "choice": "tied",
            "evidence": False,
            "threshold_nats": rules["untied_margin_nats"],
        }

    lo, mid, hi = runs.get("lr3e-4"), runs.get("lr6e-4"), runs.get("lr1.2e-3")
    lr: dict[str, Any] = {"threshold_nats": rules["lr_high_margin_nats"]}
    if not _usable(mid):
        lr.update(
            {
                "choice": LR_DEFAULT,
                "evidence": False,
                "reason": "the lr 6e-4 probe is missing or incomplete; roadmap fallback",
            }
        )
    elif mid["stability"]["unstable"]:
        lr.update(
            {
                "choice": LR_LOW,
                "evidence": True,
                "reason": "lr 6e-4 unstable",
                "unstable_reasons": mid["stability"]["unstable_reasons"],
            }
        )
        if _usable(lo):
            lr["low_unstable"] = lo["stability"]["unstable"]
    else:
        lr["evidence"] = True
        lr["final_val_6e-4"] = mid["final_val"]
        if _usable(hi):
            lr["final_val_1.2e-3"] = hi["final_val"]
            lr["high_stable"] = not hi["stability"]["unstable"]
            lr["high_advantage_nats"] = mid["final_val"] - hi["final_val"]
            go_high = lr["high_stable"] and (
                hi["final_val"] < mid["final_val"] - rules["lr_high_margin_nats"]
            )
        else:
            go_high = False
            lr["high_stable"] = None
        lr["choice"] = LR_HIGH if go_high else LR_DEFAULT
        lr["reason"] = (
            "lr 1.2e-3 stable and better by more than the threshold"
            if go_high
            else "lr 6e-4 stable"
        )
    dec["lr"] = lr
    return dec


def config_changes(decisions: dict[str, dict], full_cfg) -> dict[str, Any]:
    """The edits to configs/edgelm_100m.yaml the decisions imply (empty if none)."""
    ch: dict[str, Any] = {}
    if decisions["attention"]["choice"] == "mha":
        ch["model.n_layers"] = MHA_FALLBACK["n_layers"]
        ch["model.n_kv_heads"] = MHA_FALLBACK["n_kv_heads"]
    if decisions["embeddings"]["choice"] == "untied":
        ch["model.tie_embeddings"] = False
    lr = decisions["lr"]["choice"]
    if not math.isclose(lr, full_cfg.train.lr_peak):
        ch["train.lr_peak"] = lr
        ratio = full_cfg.train.lr_min / full_cfg.train.lr_peak
        ch["train.lr_min"] = lr * ratio  # keep the config's lr_min / lr_peak ratio
    return ch


def context_note(data_meta: dict | None, seq_len: int) -> dict[str, Any] | None:
    if not data_meta:
        return None
    pct = data_meta.get("stats", {}).get("length_percentiles", {}).get("val")
    if not pct or "p95" not in pct:
        return None
    return {
        "split": "val",
        "p50": pct.get("p50"),
        "p95": pct["p95"],
        "p99": pct.get("p99"),
        "seq_len": seq_len,
        "threshold": int(RULES["context_p95_max"]),
        "keep": pct["p95"] <= RULES["context_p95_max"],
    }


def matched_checks(runs: dict[str, dict]) -> dict[str, Any]:
    g, m, u = runs.get("gqa"), runs.get("mha"), runs.get("untied")
    out: dict[str, Any] = {
        "gqa_mha_param_rel_diff": abs(g["params"] - m["params"]) / g["params"],
        "gqa_mha_flops_rel_diff": abs(g["flops_per_token"] - m["flops_per_token"])
        / g["flops_per_token"],
    }
    proxies = [r for r in (g, m, u) if r]
    out["same_seed"] = len({r["seed"] for r in proxies}) == 1
    out["same_token_budget"] = len({r["total_tokens_config"] for r in proxies}) == 1
    done = [r for r in proxies if r.get("status") == "complete"]
    out["same_tokens_trained"] = len({r["tokens"] for r in done}) == 1 if done else None
    out["same_tokens_per_step"] = len({r.get("tokens_per_step") for r in done}) <= 1
    return out


def build_results(
    runs_dir: Path, data_meta: dict | None = None, run_status: dict | None = None
) -> dict[str, Any]:
    run_status = run_status or {}
    runs = {n: summarize_run(n, runs_dir / n, run_status.get(n)) for n in RUNS}
    full = load_config(REPO / FULL_CONFIG)
    full_params = analytic_param_count(full.model)
    decisions = decide(runs)
    return {
        "format_version": 1,
        "rules": RULES,
        "lr_values": {"default": LR_DEFAULT, "low": LR_LOW, "high": LR_HIGH},
        "mha_fallback": {
            **MHA_FALLBACK,
            "params": analytic_param_count(dataclasses.replace(full.model, **MHA_FALLBACK))[
                "total"
            ],
        },
        "full_model": {
            "params": full_params["total"],
            "embedding_share": full_params["embedding"] / full_params["total"],
            "n_layers": full.model.n_layers,
            "n_kv_heads": full.model.n_kv_heads,
            "tie_embeddings": full.model.tie_embeddings,
            "lr_peak": full.train.lr_peak,
            "lr_min": full.train.lr_min,
        },
        "runs": runs,
        "matched": matched_checks(runs),
        "decisions": decisions,
        "config_changes": config_changes(decisions, full),
        "context_length": context_note(data_meta, full.data.seq_len),
        "plots": [],
    }


# ----------------------------------------------------------------------------- plots


def make_plots(results: dict[str, Any], plots_dir: Path) -> list[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    plots_dir.mkdir(parents=True, exist_ok=True)
    runs = results["runs"]
    written = []

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for name in ("gqa", "mha", "untied"):
        curve = runs[name].get("val_curve") or []
        if not curve:
            continue
        ax1.plot([p["tokens"] / 1e6 for p in curve], [p["val_loss"] for p in curve], label=name)
        ax2.plot([p["hours"] for p in curve], [p["val_loss"] for p in curve], label=name)
    ax1.set(xlabel="tokens (M)", ylabel="val loss (nats)", title="Proxies: val loss vs tokens")
    ax2.set(xlabel="wall-clock (h)", ylabel="val loss (nats)", title="Proxies: vs wall-clock")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    path = plots_dir / "proxies_val_loss.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    written.append(path.name)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for name in ("lr3e-4", "lr6e-4", "lr1.2e-3"):
        r = runs[name]
        if r.get("train_curve"):
            ax1.plot(
                [p["step"] for p in r["train_curve"]],
                [p["loss"] for p in r["train_curve"]],
                label=name,
            )
        if r.get("val_curve"):
            ax2.plot(
                [p["step"] for p in r["val_curve"]],
                [p["val_loss"] for p in r["val_curve"]],
                marker="o",
                label=name,
            )
    ax1.set(xlabel="step", ylabel="train loss (nats)", title="LR probes: train loss")
    ax2.set(xlabel="step", ylabel="val loss (nats)", title="LR probes: val loss")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    path = plots_dir / "lr_probes_loss.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    written.append(path.name)
    return written


# ----------------------------------------------------------------------------- report


def _n(x: Any, kind: str = "loss") -> str:
    """The only number formatter of the report (tests check every number against the JSON)."""
    if x is None:
        return "n/a"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if kind == "int":
        return f"{int(x):,}"
    if kind == "loss":
        return f"{x:.4f}"
    if kind == "lr":
        return f"{x:g}"
    if kind == "pct":
        return f"{100 * x:.1f}%"
    if kind == "pct3":
        return f"{100 * x:.3f}%"
    if kind == "h":
        return f"{x / 3600:.2f} h"
    if kind == "ratio":
        return f"{x:.1f}×"
    if kind == "gb":
        return f"{x:.2f} GB"
    if kind == "mtok":
        return f"{x / 1e6:.1f}M"
    raise ValueError(kind)


def _change_value(key: str, value: Any) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if key.startswith("train.lr"):
        return _n(value, "lr")
    return _n(value, "int")


def render_report(
    results: dict[str, Any], plots_rel: str = "../experiments/ablations/plots"
) -> str:
    R, runs, dec = results["rules"], results["runs"], results["decisions"]
    full = results["full_model"]
    L: list[str] = []
    a = L.append
    a("# EdgeLM ablation report")
    a("")
    a(
        "Rendered by `experiments/ablations/analyze.py` from `benchmarks/results/ablations.json`; "
        "every number below is read from that file. All decisions use the val split; no test "
        "data is read."
    )
    a("")
    a("## Decisions")
    a("")
    a("| Question | Choice | Evidence |")
    a("|---|---|---|")
    at = dec["attention"]
    if at["evidence"]:
        a(
            f"| Attention | **{at['choice'].upper()}** | MHA advantage "
            f"{_n(at['mha_advantage_nats'])} nats vs threshold {_n(at['threshold_nats'])}"
            f"{'' if at['detectable'] else ': no detectable difference'} |"
        )
    else:
        a(
            f"| Attention | **{at['choice'].upper()}** (default) | a proxy run is missing or "
            "incomplete |"
        )
    em = dec["embeddings"]
    if em["evidence"]:
        a(
            f"| Embeddings | **{em['choice']}** | untied advantage "
            f"{_n(em['untied_advantage_nats'])} nats vs threshold {_n(em['threshold_nats'])}"
            f"{'' if em['detectable'] else ': no detectable difference'} |"
        )
    else:
        a(f"| Embeddings | **{em['choice']}** (default) | a proxy run is missing or incomplete |")
    lr = dec["lr"]
    a(f"| Peak LR | **{_n(lr['choice'], 'lr')}** | {lr['reason']} |")
    ctx = results.get("context_length")
    if ctx:
        a(
            f"| Context length | **{_n(ctx['seq_len'], 'int')}** "
            f"{'(kept)' if ctx['keep'] else '(review)'} | val p95 document length "
            f"{_n(ctx['p95'], 'int')} tokens vs threshold {_n(ctx['threshold'], 'int')}; not "
            "ablated |"
        )
    a("")
    ch = results["config_changes"]
    if ch:
        a(
            "Changes to `configs/edgelm_100m.yaml`: "
            + ", ".join(f"`{k}` → {_change_value(k, v)}" for k, v in ch.items())
            + "."
        )
    else:
        a(
            "No change to `configs/edgelm_100m.yaml`: the full model keeps "
            f"{_n(full['n_layers'], 'int')} layers, {_n(full['n_kv_heads'], 'int')} KV heads, "
            f"{'tied' if full['tie_embeddings'] else 'untied'} embeddings and peak LR "
            f"{_n(full['lr_peak'], 'lr')}."
        )
    a("")

    a("## Proxy runs")
    a("")
    a(
        "| Run | Params | Embedding share | FLOPs/token | Status | Tokens | Final val | Wall-clock "
        "| Mean tok/s | Max spike | Grad norm max / p50 | Min loss scale | Peak mem |"
    )
    a("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name in ("gqa", "mha", "untied"):
        r = runs[name]
        s = r.get("stability") or {}
        a(
            f"| {name} | {_n(r['params'], 'int')} | {_n(r['embedding_share'], 'pct')} | "
            f"{_n(r['flops_per_token'], 'int')} | {r['status']} | {_n(r.get('tokens'), 'int')} | "
            f"{_n(r.get('final_val'))} | {_n(r.get('wall_clock_s'), 'h')} | "
            f"{_n(r.get('mean_tok_per_s'), 'int')} | {_n(s.get('max_spike_nats'))} | "
            f"{_n(s.get('grad_norm_max'))} / {_n(s.get('grad_norm_p50'))} | "
            f"{_n(s.get('min_loss_scale'), 'int')} | {_n(r.get('max_mem_gb'), 'gb')} |"
        )
    a("")
    mt = results["matched"]
    a(
        "Matching: GQA and MHA parameters differ by "
        f"{_n(mt['gqa_mha_param_rel_diff'], 'pct3')} and "
        f"FLOPs per token by {_n(mt['gqa_mha_flops_rel_diff'], 'pct')}. Same seed: "
        f"{_n(mt['same_seed'])}; same token budget: {_n(mt['same_token_budget'])}; same tokens "
        f"trained: {_n(mt['same_tokens_trained'])}; same tokens per step: "
        f"{_n(mt['same_tokens_per_step'])}. Final val is the mean of the last "
        f"{_n(R['final_val_evals'], 'int')} val evals."
    )
    a("")

    a("## LR probes (full model)")
    a("")
    a(
        "| Run | Peak LR (config / logged) | Status | Final val | Max spike (step) | Grad norm "
        "max / p50 | Min loss scale | Unstable |"
    )
    a("|---|---|---|---|---|---|---|---|")
    for name in ("lr3e-4", "lr6e-4", "lr1.2e-3"):
        r = runs[name]
        s = r.get("stability") or {}
        why = ", ".join(s.get("unstable_reasons") or []) or "no"
        a(
            f"| {name} | {_n(r['lr_peak'], 'lr')} / {_n(r.get('lr_peak_logged'), 'lr')} | "
            f"{r['status']} | {_n(r.get('final_val'))} | {_n(s.get('max_spike_nats'))} "
            f"({_n(s.get('max_spike_step'), 'int')}) | {_n(s.get('grad_norm_max'))} / "
            f"{_n(s.get('grad_norm_p50'))} | {_n(s.get('min_loss_scale'), 'int')} | {why} |"
        )
    a("")
    first = next(
        (
            runs[n]["stability"]["window_first_step"]
            for n in ("lr6e-4", "lr3e-4", "lr1.2e-3")
            if runs[n].get("stability")
        ),
        None,
    )
    a(
        f"Instability means any of: train loss more than {_n(R['spike_nats'])} nats above its EMA "
        f"(decay {_n(R['ema_decay'], 'lr')}), loss scale below {_n(R['min_loss_scale'], 'int')}, "
        f"or max grad norm above {_n(R['grad_norm_ratio'], 'ratio')} its median, all measured "
        f"after the warmup steps (first step counted: {_n(first, 'int')}). The probes' cosine "
        "schedules are short, so they test early-training stability, not final quality."
    )
    a("")

    if results.get("plots"):
        a("## Plots")
        a("")
        for p in results["plots"]:
            a(f"![{p}]({plots_rel}/{p})")
            a("")

    a("## Limitations")
    a("")
    a(
        "- One seed per configuration: differences inside the thresholds are reported as no "
        "detectable difference."
    )
    a(
        f"- Proxy scale: the embedding is {_n(runs['gqa']['embedding_share'], 'pct')} of the GQA "
        f"proxy's parameters but {_n(full['embedding_share'], 'pct')} of the full model's, so the "
        "proxies exaggerate the tied/untied effect."
    )
    a(
        f"- The proxies train {_n(runs['gqa']['total_tokens_config'], 'mtok')} tokens; the ranking "
        "at the full model's budget may differ."
    )
    failed = [n for n, r in runs.items() if r["status"] != "complete"]
    if failed:
        a(
            f"- Runs not complete: {', '.join(failed)}. Their decisions fall back to the defaults "
            "where noted above."
        )
    a("")
    return "\n".join(L)


# ----------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs-dir", required=True, type=Path)
    ap.add_argument("--out-json", required=True, type=Path)
    ap.add_argument("--out-md", required=True, type=Path)
    ap.add_argument("--plots-dir", type=Path, default=None)
    ap.add_argument(
        "--data-meta",
        type=Path,
        default=None,
        help="Phase 2 meta JSON (for the val document-length percentiles)",
    )
    ap.add_argument(
        "--run-status",
        type=Path,
        default=None,
        help="runs.json written by the notebook (exit codes, batch layout)",
    )
    args = ap.parse_args(argv)

    meta = json.loads(args.data_meta.read_text(encoding="utf-8")) if args.data_meta else None
    status = json.loads(args.run_status.read_text(encoding="utf-8")) if args.run_status else None
    results = build_results(args.runs_dir, meta, status)
    if args.plots_dir is not None:
        results["plots"] = make_plots(results, args.plots_dir)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    # The report is rendered from the JSON as written, not from the in-memory dict.
    written = json.loads(args.out_json.read_text(encoding="utf-8"))
    plots_rel = (
        os.path.relpath(args.plots_dir, args.out_md.parent).replace(os.sep, "/")
        if args.plots_dir is not None
        else "."
    )
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(render_report(written, plots_rel) + "\n", encoding="utf-8")
    for k, d in written["decisions"].items():
        print(f"[analyze] {k}: {d['choice']} (evidence: {d['evidence']})")
    print(f"[analyze] config changes: {written['config_changes'] or 'none'}")
    print(f"[analyze] wrote {args.out_json} and {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
