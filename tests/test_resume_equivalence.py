"""P4-AC2: bit-exact resume on CPU (world size 2, grad accum 3, FP32, deterministic).

Run A trains 12 steps straight. Run B trains 6 steps, saves, exits; then a NEW process group
resumes from that checkpoint and trains the remaining 6. Parameters, optimizer state, losses
and the data position must be identical. The train shard is small enough that the data stream
rolls over into epoch 1 after the resume point, so the epoch logic is covered too.
"""

from __future__ import annotations

import sys

import pytest

torch = pytest.importorskip("torch")

from safetensors.torch import load_file  # noqa: E402
from train_helpers import spawn_train, tiny_exp_cfg  # noqa: E402

from edgelm.training.checkpoint import find_latest_complete  # noqa: E402

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="gloo multi-process tests run on Linux (CI / container)"
)

STEPS, SPLIT = 12, 6


def _cfg(tiny_data, ckpt):
    # tokens/step = micro 2 * accum 3 * world 2 * seq 32 = 384
    return tiny_exp_cfg(
        tiny_data,
        ckpt,
        total_tokens=384 * STEPS,
        grad_accum_steps=3,
        eval_every=4,
        ckpt_every=1000,
        warmup_steps=3,
    )


def _optimizer_state(path):
    return torch.load(path / "train_state.pt", map_location="cpu", weights_only=True)


def test_resume_is_bit_exact(tiny_data, tmp_path):
    a = spawn_train(tmp_path, "A", _cfg(tiny_data, tmp_path / "ckA"))
    b1 = spawn_train(
        tmp_path,
        "B1",
        _cfg(tiny_data, tmp_path / "ckB"),
        trainer_kwargs={"stop_after_steps": SPLIT},
    )
    b2 = spawn_train(
        tmp_path, "B2", _cfg(tiny_data, tmp_path / "ckB"), trainer_kwargs={"resume": "auto"}
    )

    for r in range(2):
        assert (
            b1[r]["summary"]["step"] == SPLIT
            and b1[r]["summary"]["stop_reason"] == "stop_after_steps"
        )
        assert b2[r]["summary"]["resumed_from"].endswith(f"step_{SPLIT}")
        assert len(a[r]["losses"]) == STEPS
        assert b1[r]["losses"] + b2[r]["losses"] == a[r]["losses"]  # exact float equality
        assert b2[r]["data_state"] == a[r]["data_state"]
    assert a[0]["data_state"]["epoch"] >= 1, "test should cross an epoch boundary"

    ck_a, ck_b = find_latest_complete(tmp_path / "ckA"), find_latest_complete(tmp_path / "ckB")
    assert ck_a.name == ck_b.name == f"step_{STEPS}"
    wa, wb = load_file(ck_a / "model.safetensors"), load_file(ck_b / "model.safetensors")
    assert wa.keys() == wb.keys()
    for k in wa:
        assert torch.equal(wa[k], wb[k]), k

    sa, sb = _optimizer_state(ck_a), _optimizer_state(ck_b)
    assert sa["data_state"] == sb["data_state"]
    assert sa["train_state"]["step"] == sb["train_state"]["step"] == STEPS
    assert sa["train_state"]["tokens_seen"] == sb["train_state"]["tokens_seen"]
    oa, ob = sa["optimizer"], sb["optimizer"]
    assert oa["param_groups"] == ob["param_groups"]
    assert oa["state"].keys() == ob["state"].keys()
    for pid in oa["state"]:
        for name, t in oa["state"][pid].items():
            assert torch.equal(t, ob["state"][pid][name]), (pid, name)
