"""P4-AC5: grad accumulation 4 x micro 2 == accumulation 1 x micro 8 (FP32, <= 1e-6)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from train_helpers import TINY_MODEL  # noqa: E402

from edgelm.data.loader import PackedDataStream  # noqa: E402
from edgelm.data.shards import open_shard  # noqa: E402
from edgelm.model.transformer import EdgeLMForCausalLM  # noqa: E402
from edgelm.training.trainer import run_micro_steps  # noqa: E402
from edgelm.utils.config import ModelConfig  # noqa: E402

TOL = 1e-6


def _grads(tiny_data, micro: int, accum: int):
    torch.manual_seed(0)
    model = EdgeLMForCausalLM(ModelConfig(**TINY_MODEL))
    stream = PackedDataStream(open_shard(tiny_data / "train.bin"), 32, micro, 0, 1, seed=5)
    batches = [stream.next_batch() for _ in range(accum)]
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    loss = run_micro_steps(model, batches, scaler, torch.device("cpu"), amp_enabled=False)
    grads = {n: p.grad.clone() for n, p in model.named_parameters()}
    return loss, grads, stream.state_dict()


def test_accum4_micro2_equals_accum1_micro8(tiny_data):
    loss_a, grads_a, state_a = _grads(tiny_data, micro=2, accum=4)
    loss_b, grads_b, state_b = _grads(tiny_data, micro=8, accum=1)
    assert state_a == state_b == {"epoch": 0, "cursor": 8}  # same 8 chunks consumed
    assert abs(float(loss_a) - float(loss_b)) <= TOL
    assert grads_a.keys() == grads_b.keys()
    worst = max(float((grads_a[n] - grads_b[n]).abs().max()) for n in grads_a)
    assert worst <= TOL, f"max |grad diff| = {worst:.3e}"
    assert any(float(g.abs().max()) > 1e-4 for g in grads_a.values())  # not trivially zero
