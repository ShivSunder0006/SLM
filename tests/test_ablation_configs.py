"""Phase 6: ablation configs, decision rules and the analysis report (no torch, no GPU)."""

from __future__ import annotations

import importlib.util
import json
import math
import re
import shutil
from pathlib import Path
from typing import Any

import pytest

from edgelm.model.param_count import analytic_param_count
from edgelm.utils.config import load_config, to_dict

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "configs"
NOTEBOOK = REPO / "notebooks" / "kaggle" / "02_ablations.ipynb"


def _load_analyze():
    path = REPO / "experiments" / "ablations" / "analyze.py"
    spec = importlib.util.spec_from_file_location("ablation_analyze", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


AN = _load_analyze()


def _cfg(name: str, overrides: list[str] | None = None):
    return load_config(CONFIGS / f"{name}.yaml", overrides)


def _flat(d: dict, prefix: str = "") -> dict[str, Any]:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flat(v, key + "."))
        else:
            out[key] = v
    return out


# ----------------------------------------------------------------------------- configs


def test_proxy_params():
    assert analytic_param_count(_cfg("ablation_proxy_gqa").model)["total"] == 17_308_800
    assert analytic_param_count(_cfg("ablation_proxy_mha").model)["total"] == 17_308_032
    assert analytic_param_count(_cfg("ablation_proxy_untied").model)["total"] == 20_454_528
    assert analytic_param_count(_cfg("ablation_lrprobe_100m").model)["total"] == 100_687_104


def test_matched_params_within_0_01_percent():
    g = analytic_param_count(_cfg("ablation_proxy_gqa").model)["total"]
    m = analytic_param_count(_cfg("ablation_proxy_mha").model)["total"]
    assert abs(g - m) / g < 1e-4


def test_proxies_differ_only_in_architecture():
    """Same data order, tokens, batch layout and schedule (P6-AC2)."""
    allowed = {"model.n_layers", "model.n_kv_heads", "model.tie_embeddings", "log.run_name"}
    base = _flat(to_dict(_cfg("ablation_proxy_gqa")))
    for name in ("ablation_proxy_mha", "ablation_proxy_untied"):
        other = _flat(to_dict(_cfg(name)))
        diff = {k for k in base if base[k] != other[k]}
        assert diff <= allowed, (name, diff - allowed)
    c = _cfg("ablation_proxy_gqa")
    t = c.train
    assert t.micro_batch_size * t.grad_accum_steps * c.data.seq_len * 2 == 131_072
    assert t.total_tokens == 150_000_000 and t.total_tokens // 131_072 == 1_144
    assert (t.seed, t.lr_peak, t.lr_min, t.warmup_steps, t.eval_every) == (
        1234,
        1e-3,
        1e-4,
        100,
        50,
    )
    assert t.hub_repo_id is None and not t.compile
    assert (c.model.d_model, c.model.n_heads, c.model.ffn_dim, c.model.max_seq_len) == (
        384,
        6,
        1024,
        512,
    )


def test_lrprobe_is_the_full_config_for_100_steps():
    allowed = {
        "train.total_tokens",
        "train.warmup_steps",
        "train.eval_every",
        "train.ckpt_every",
        "log.run_name",
        "log.log_every",
    }
    full = _flat(to_dict(_cfg("edgelm_100m")))
    probe = _flat(to_dict(_cfg("ablation_lrprobe_100m")))
    assert {k for k in full if full[k] != probe[k]} <= allowed
    p = _cfg("ablation_lrprobe_100m")
    per_step = p.train.micro_batch_size * p.train.grad_accum_steps * p.data.seq_len * 2
    assert per_step == 262_144 and p.train.total_tokens // per_step == 100
    assert p.train.warmup_steps == 30 and p.train.hub_repo_id is None
    for lr in ("3.0e-4", "6.0e-4", "1.2e-3"):
        assert math.isclose(
            _cfg("ablation_lrprobe_100m", [f"train.lr_peak={lr}"]).train.lr_peak, float(lr)
        )


def test_flops_tied_equals_untied():
    g, u = _cfg("ablation_proxy_gqa"), _cfg("ablation_proxy_untied")
    assert AN.flops_per_token(g.model, 512) == AN.flops_per_token(u.model, 512)
    assert AN.flops_per_token(g.model, 512) == 6 * 17_308_800 + 12 * 9 * 384 * 512
    m = _cfg("ablation_proxy_mha")
    rel = abs(AN.flops_per_token(g.model, 512) - AN.flops_per_token(m.model, 512))
    assert rel / AN.flops_per_token(g.model, 512) < 0.02


# ----------------------------------------------------------------------------- synthetic runs


def write_run(
    root: Path,
    name: str,
    final_val: float,
    *,
    grad_spike_step: int | None = None,
    loss_spike_step: int | None = None,
    min_scale: float | None = None,
    complete: bool = True,
) -> None:
    """A metrics.jsonl shaped like the trainer's, whose last 3 val evals equal ``final_val``."""
    cfg_file, overrides, _ = AN.RUNS[name]
    cfg = load_config(REPO / cfg_file, overrides)
    t = cfg.train
    tps = t.micro_batch_size * t.grad_accum_steps * cfg.data.seq_len * 2
    n = t.total_tokens // tps
    last = n if complete else n // 2
    d = root / name
    d.mkdir(parents=True)
    recs: list[dict] = [
        {"step": 0, "time": 1000.0, "event": "start", "total_steps": n, "tokens_per_step": tps}
    ]
    evals = [s for s in range(t.eval_every, n + 1, t.eval_every)]
    if n not in evals:
        evals.append(n)
    tail = set(evals[-3:])
    for s in range(1, last + 1):
        loss = final_val + 0.05 + 4.0 * math.exp(-s / (n / 8))
        if loss_spike_step == s:
            loss += 1.0
        g = 1.0 + 0.1 * math.sin(s)
        if grad_spike_step == s:
            g = 50.0
        scale = 65536.0
        if min_scale is not None and s > n // 2:
            scale = min_scale
        recs.append(
            {
                "step": s,
                "time": 1000.0 + 2.0 * s,
                "loss": loss,
                "lr": t.lr_peak,
                "grad_norm": g,
                "loss_scale": scale,
                "skipped_steps": 0,
                "tokens_seen": s * tps,
                "tok_per_s": 1000.0 + s,
                "max_mem_gb": 5.5,
            }
        )
        if s in evals:
            v = final_val if s in tail else final_val + 0.1
            recs.append({"step": s, "time": 1000.0 + 2.0 * s + 1, "val_loss": v})
    if complete:
        recs.append({"step": n, "time": 1000.0 + 2.0 * n + 5, "event": "stop", "reason": "done"})
    (d / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")


DEFAULT_VALS = {
    "gqa": 2.5,
    "mha": 2.5,
    "untied": 2.5,
    "lr3e-4": 3.5,
    "lr6e-4": 3.4,
    "lr1.2e-3": 3.38,
}


def make_runs(
    root: Path, vals: dict[str, float] | None = None, skip: tuple[str, ...] = (), **per_run: dict
) -> Path:
    vals = {**DEFAULT_VALS, **(vals or {})}
    for name in AN.RUNS:
        if name not in skip:
            write_run(
                root, name, vals[name], **per_run.get(name.replace(".", "_").replace("-", "_"), {})
            )
    return root


@pytest.fixture
def runs_dir(tmp_path: Path) -> Path:
    return make_runs(tmp_path / "runs")


def _decide(root: Path) -> dict:
    return AN.build_results(root)["decisions"]


# ----------------------------------------------------------------------------- decision rules


@pytest.mark.parametrize(
    ("mha", "choice"),
    [(2.479, "mha"), (2.48, "gqa"), (2.49, "gqa"), (2.6, "gqa")],  # 2.48: exactly 0.02, keep GQA
)
def test_decision_attention(tmp_path, mha, choice):
    d = _decide(make_runs(tmp_path, {"gqa": 2.5, "mha": mha}))["attention"]
    assert d["choice"] == choice and d["evidence"]
    assert d["detectable"] == (choice == "mha" or mha >= 2.6)


@pytest.mark.parametrize(("untied", "choice"), [(2.469, "untied"), (2.47, "tied"), (2.6, "tied")])
def test_decision_embeddings(tmp_path, untied, choice):
    d = _decide(make_runs(tmp_path, {"gqa": 2.5, "untied": untied}))["embeddings"]
    assert d["choice"] == choice


@pytest.mark.parametrize(
    ("vals", "extra", "choice"),
    [
        ({"lr6e-4": 3.4, "lr1.2e-3": 3.38}, {}, 6e-4),  # high is better, but not by > 0.05
        ({"lr6e-4": 3.4, "lr1.2e-3": 3.35}, {}, 6e-4),  # exactly 0.05: tie keeps 6e-4
        ({"lr6e-4": 3.4, "lr1.2e-3": 3.3}, {}, 1e-3),  # stable and better by 0.1
        ({"lr6e-4": 3.4, "lr1.2e-3": 3.3}, {"lr1_2e_3": {"grad_spike_step": 60}}, 6e-4),
        ({"lr6e-4": 3.4}, {"lr6e_4": {"loss_spike_step": 70}}, 3e-4),
        ({"lr6e-4": 3.4}, {"lr6e_4": {"min_scale": 0.5}}, 3e-4),
        ({"lr6e-4": 3.4}, {"lr6e_4": {"grad_spike_step": 60}}, 3e-4),
    ],
)
def test_decision_lr(tmp_path, vals, extra, choice):
    d = _decide(make_runs(tmp_path, vals, **extra))["lr"]
    assert math.isclose(d["choice"], choice) and d["evidence"]


def test_warmup_is_excluded_from_instability(tmp_path):
    """ADR-018: grad norms right after init are far above the median (pilot: 21.9x at step
    22), so the checks start after the warmup steps."""
    root = make_runs(tmp_path, lr6e_4={"grad_spike_step": 10, "loss_spike_step": 12})
    res = AN.build_results(root)
    st = res["runs"]["lr6e-4"]["stability"]
    assert not st["unstable"] and st["window_first_step"] == 31
    assert math.isclose(res["decisions"]["lr"]["choice"], 6e-4)


def test_missing_and_incomplete_runs_keep_defaults(tmp_path):
    root = make_runs(tmp_path, skip=("mha",), lr6e_4={"complete": False})
    res = AN.build_results(root)
    assert res["runs"]["mha"]["status"] == "missing"
    assert res["runs"]["lr6e-4"]["status"] == "incomplete"
    dec = res["decisions"]
    assert dec["attention"] == {"choice": "gqa", "evidence": False, "threshold_nats": 0.02}
    assert math.isclose(dec["lr"]["choice"], 6e-4) and not dec["lr"]["evidence"]
    md = AN.render_report(res)
    assert "Runs not complete: mha, lr6e-4" in md


def test_config_changes(tmp_path):
    res = AN.build_results(make_runs(tmp_path, {"mha": 2.4, "untied": 2.4, "lr1.2e-3": 3.3}))
    assert res["config_changes"] == {
        "model.n_layers": 13,
        "model.n_kv_heads": 12,
        "model.tie_embeddings": False,
        "train.lr_peak": 1e-3,
        "train.lr_min": pytest.approx(1e-4),
    }
    assert res["mha_fallback"]["params"] == 98_324_736
    assert AN.build_results(make_runs(tmp_path / "b"))["config_changes"] == {}


def test_matched_checks(runs_dir):
    mt = AN.build_results(runs_dir)["matched"]
    assert mt["gqa_mha_param_rel_diff"] < 1e-4
    assert mt["same_seed"] and mt["same_token_budget"] and mt["same_tokens_trained"]
    assert mt["same_tokens_per_step"]


# ----------------------------------------------------------------------------- report


def _json_number_strings(obj: Any) -> set[str]:
    """Every rendering of every number the JSON holds (values, and digits inside strings)."""
    out: set[str] = set()

    def add(x: float) -> None:
        for s in (
            f"{x:.4f}",
            f"{x:g}",
            f"{100 * x:.1f}",
            f"{100 * x:.3f}",
            f"{x / 3600:.2f}",
            f"{x:.1f}",
            f"{x:.2f}",
            f"{x / 1e6:.1f}",
            f"{int(x):,}",
            str(x),
        ):
            out.add(s)
            out.add(s.lstrip("-"))  # the report regex reads "-0.01" as "0.01"

    def walk(o: Any) -> None:
        if isinstance(o, bool) or o is None:
            return
        if isinstance(o, (int, float)):
            add(o)
        elif isinstance(o, str):
            out.update(re.findall(r"\d[\d.,e-]*", o))
        elif isinstance(o, dict):
            for k, v in o.items():
                walk(k)
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(obj)
    return out


def test_report_numbers_from_json(runs_dir, tmp_path, repo_root):
    meta = repo_root / "benchmarks" / "results" / "phase2_full_meta.json"
    out_json, out_md = tmp_path / "ablations.json", tmp_path / "docs" / "ablation_report.md"
    rc = AN.main(
        [
            "--runs-dir",
            str(runs_dir),
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
            "--data-meta",
            str(meta),
        ]
    )
    assert rc == 0
    data = json.loads(out_json.read_text())
    md = out_md.read_text(encoding="utf-8")
    assert md.strip() == AN.render_report(data, ".").strip()
    allowed = _json_number_strings(data)
    tokens = [t.rstrip(".,") for t in re.findall(r"\d[\d.,]*(?:e-?\d+)?", md)]
    stray = sorted({t for t in tokens if t and t not in allowed})
    assert not stray, f"numbers in the report that are not in the JSON: {stray}"
    for key in ("rules", "runs", "matched", "decisions", "config_changes", "context_length"):
        assert key in data
    for d in data["decisions"].values():
        assert "choice" in d and "evidence" in d
    assert data["context_length"]["split"] == "val" and data["context_length"]["keep"]


def test_plots_written(runs_dir, tmp_path):
    pytest.importorskip("matplotlib")
    out_json, out_md = tmp_path / "a.json", tmp_path / "a.md"
    AN.main(
        [
            "--runs-dir",
            str(runs_dir),
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
            "--plots-dir",
            str(tmp_path / "plots"),
        ]
    )
    data = json.loads(out_json.read_text())
    assert data["plots"] == ["proxies_val_loss.png", "lr_probes_loss.png"]
    assert all((tmp_path / "plots" / p).stat().st_size > 1000 for p in data["plots"])
    assert "![proxies_val_loss.png](plots/proxies_val_loss.png)" in out_md.read_text("utf-8")


# ----------------------------------------------------------------------------- notebook, P6-AC5


def test_no_test_split_anywhere():
    """P6-AC5: the analysis reads only val numbers; the notebook never touches the test split."""
    src = (REPO / "experiments" / "ablations" / "analyze.py").read_text(encoding="utf-8")
    assert "test.bin" not in src and "test_file" not in src
    assert '"test"' not in src
    nb = NOTEBOOK.read_text(encoding="utf-8")
    assert "test.bin" not in nb and "test_file" not in nb


def test_notebook_runs_every_ablation():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    code = "\n".join(
        "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        for c in nb["cells"]
        if c["cell_type"] == "code"
    )
    for name in AN.RUNS:
        assert f'"{name}"' in code, name
    for cfg_file in {v[0] for v in AN.RUNS.values()}:
        assert cfg_file in code, cfg_file
    assert "--nproc_per_node=2" in code and "--resume auto" in code
    assert "analyze.py" in code
    assert all(not c.get("outputs") for c in nb["cells"] if c["cell_type"] == "code")


def test_scratch_copy_is_isolated(tmp_path, runs_dir):
    """Re-running the analysis on a copy gives identical JSON (deterministic, no hidden state)."""
    copy = tmp_path / "copy"
    shutil.copytree(runs_dir, copy)
    a = AN.build_results(runs_dir)
    b = AN.build_results(copy)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
