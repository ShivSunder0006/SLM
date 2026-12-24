"""Pure-Python parts of benchmarks/throughput_sweep.py (no GPU, no torch)."""

from __future__ import annotations

import pytest
from bench_helpers import load_bench

from edgelm.utils.config import load_config

sweep = load_bench("throughput_sweep")


def test_flops_per_token_100m(configs_dir):
    cfg = load_config(configs_dir / "edgelm_100m.yaml")
    assert sweep.flops_per_token(cfg) == 6 * 100_687_104 + 12 * 15 * 768 * 512


def test_flops_per_token_pilot(configs_dir):
    cfg = load_config(configs_dir / "pilot_10m.yaml")
    assert sweep.flops_per_token(cfg) == 6 * 12_587_904 + 12 * 6 * 384 * 512


def test_grad_accum_derivation():
    t = 262_144
    assert [sweep.grad_accum_for(t, m, 512, 2) for m in (8, 16, 32, 64)] == [32, 16, 8, 4]
    assert [sweep.grad_accum_for(t, m, 512, 1) for m in (8, 16, 32, 64)] == [64, 32, 16, 8]
    for m in (8, 16, 32, 64):
        for w in (1, 2):
            assert sweep.grad_accum_for(t, m, 512, w) * m * 512 * w == t
    with pytest.raises(ValueError, match="not a multiple"):
        sweep.grad_accum_for(t, 24, 512, 2)
    with pytest.raises(ValueError):
        sweep.grad_accum_for(t, 0, 512, 2)


def test_result_merge_by_key():
    k1 = sweep.point_key("edgelm_100m", 2, 32, False)
    k2 = sweep.point_key("edgelm_100m", 2, 64, True)
    assert k1 == "edgelm_100m|world=2|micro_bs=32|compile=off"
    run_a, run_b = {"run": "a"}, {"run": "b"}
    first = sweep.merge_results(None, {k1: {"status": "ok", "tok_per_s": 1.0}}, run_a)
    second = sweep.merge_results(first, {k2: {"status": "oom"}}, run_b)
    third = sweep.merge_results(second, {k1: {"status": "ok", "tok_per_s": 2.0}}, run_b)
    assert third["points"][k1]["tok_per_s"] == 2.0  # newer value wins
    assert third["points"][k2] == {"status": "oom"}  # other keys kept
    assert third["runs"] == [run_a, run_b]  # no duplicate run meta
    assert first["points"][k1]["tok_per_s"] == 1.0  # inputs not mutated
    with pytest.raises(ValueError, match="format"):
        sweep.merge_results({"format_version": 99}, {}, {})


def _pt(tps, reserved, status="ok", finite=True):
    return {
        "status": status,
        "tok_per_s": tps,
        "max_mem_reserved_gb": reserved,
        "loss_finite": finite,
    }


def test_choose_config_fastest_within_memory_cap():
    k = lambda w, m, c=False: sweep.point_key("edgelm_100m", w, m, c)  # noqa: E731
    results = {
        "points": {
            k(2, 8): _pt(50_000, 6.0),
            k(2, 16): _pt(60_000, 9.0),
            k(2, 32): _pt(70_000, 14.2),  # fastest but over the 13.5 GB cap
            k(2, 64): {"status": "oom"},
            k(2, 16, True): _pt(65_000, 8.5, finite=False),  # NaN loss: never chosen
            k(1, 16): _pt(90_000, 9.0),  # other world size
            "other|world=2|micro_bs=8|compile=off": _pt(1e9, 1.0),
        }
    }
    assert sweep.choose_config(results, "edgelm_100m", world=2) == k(2, 16)
    assert sweep.choose_config(results, "edgelm_100m", world=2, max_reserved_gb=15) == k(2, 32)
    assert sweep.choose_config({"points": {}}, "edgelm_100m") is None


def test_classify_sdpa_kernels():
    c = sweep.classify_sdpa_kernels
    assert c(["void pytorch_flash::flash_fwd_kernel<...>"]) == "FLASH_ATTENTION"
    assert c(["fmha_cutlassF_f16_aligned_64x64_rf_sm75", "fmha_cutlassB_f16"]) == (
        "EFFICIENT_ATTENTION"
    )
    assert c(["cudnn_generated_fort_native_sdpa_sm80_flash_fprop"]) == "FLASH_ATTENTION"
    assert c(["cudnn_sdpa_fprop_kernel"]) == "CUDNN_ATTENTION"
    assert c(["volta_h884gemm", "softmax_warp_forward"]) == "MATH"
    assert c(["elementwise_kernel"]) == "unknown"


def test_percentile_and_failure_status():
    assert sweep.percentile([1.0, 2.0, 3.0, 4.0], 50) == 2.5
    assert sweep.percentile([5.0], 90) == 5.0
    assert sweep.percentile([1.0, 2.0, 3.0, 4.0, 5.0], 90) == pytest.approx(4.6)
    assert sweep.failure_status("torch.OutOfMemoryError: CUDA out of memory.") == "oom"
    assert sweep.failure_status("RuntimeError: boom") == "error"
