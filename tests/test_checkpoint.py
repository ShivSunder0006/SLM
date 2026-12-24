"""P4-AC6 / P4-AC8: atomic checkpoints, pruning, config-hash guard, RNG restore."""

from __future__ import annotations

import dataclasses
import json
import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from train_helpers import tiny_exp_cfg  # noqa: E402

from edgelm.model.transformer import EdgeLMForCausalLM  # noqa: E402
from edgelm.training import checkpoint as ckpt  # noqa: E402
from edgelm.training.checkpoint import (  # noqa: E402
    COMPLETE,
    ConfigMismatchError,
    TrainState,
    find_latest_complete,
    list_complete,
    load_checkpoint,
    save_checkpoint,
)
from edgelm.training.distributed import DistInfo  # noqa: E402
from edgelm.training.optim import build_optimizer  # noqa: E402

DIST = DistInfo(rank=0, local_rank=0, world_size=1, device=torch.device("cpu"), is_main=True)


@pytest.fixture
def setup(tmp_path):
    cfg = tiny_exp_cfg(tmp_path / "data", tmp_path / "ckpt")
    torch.manual_seed(0)
    model = EdgeLMForCausalLM(cfg.model)
    opt = build_optimizer(model, cfg.train, torch.device("cpu"))
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    # one real step so the optimizer has state
    x = torch.randint(0, cfg.model.vocab_size, (2, 16))
    _, loss = model(x, x)
    loss.backward()
    opt.step()
    opt.zero_grad()
    return cfg, model, opt, scaler


def _save(setup, step, **kw):
    cfg, model, opt, scaler = setup
    state = TrainState(step=step, tokens_seen=step * 64)
    return save_checkpoint(
        cfg.train.ckpt_dir,
        step,
        model,
        opt,
        scaler,
        state,
        {"epoch": 0, "cursor": 4 * step},
        cfg,
        DIST,
        **kw,
    )


def test_layout_and_complete_marker(setup):
    path = _save(setup, 3, data_meta_sha256="ab" * 32, val_loss=4.2, is_best=True)
    assert path.name == "step_3" and (path / COMPLETE).is_file()
    names = {p.name for p in path.iterdir()}
    assert {
        "model.safetensors",
        "train_state.pt",
        "rng_rank0.pt",
        "config.yaml",
        "meta.json",
    } <= names
    marker = json.loads((path / COMPLETE).read_text())
    assert marker["step"] == 3 and set(marker["files"]) == names - {COMPLETE}
    meta = json.loads((path / "meta.json").read_text())
    assert meta["step"] == 3 and meta["data_meta_sha256"] == "ab" * 32
    assert meta["val_loss"] == 4.2 and meta["is_best"] is True and meta["world_size"] == 1
    assert len(meta["config_hash"]) == 64
    assert not (path.parent / "step_3.tmp").exists()


def test_atomic_save_ignores_tmp(setup, monkeypatch):
    root = setup[0].train.ckpt_dir
    first = _save(setup, 1)

    # crash after the rename but before COMPLETE: step_2 exists without the marker
    def boom(*a, **k):
        raise RuntimeError("killed before COMPLETE")

    monkeypatch.setattr(ckpt, "_write_complete", boom)
    with pytest.raises(RuntimeError, match="killed"):
        _save(setup, 2)
    monkeypatch.undo()
    assert (first.parent / "step_2").is_dir()
    assert find_latest_complete(root) == first

    # crash while writing the tmp dir: step_3.tmp is left behind
    monkeypatch.setattr(ckpt, "save_weights", boom)
    with pytest.raises(RuntimeError, match="killed"):
        _save(setup, 3)
    monkeypatch.undo()
    assert (first.parent / "step_3.tmp").is_dir()
    assert find_latest_complete(root) == first
    with pytest.raises(FileNotFoundError):
        load_checkpoint(first.parent / "step_2", setup[1], None, None, DIST)

    # the next good save replaces the incomplete step_2 and prunes the leftovers
    good = _save(setup, 2)
    assert find_latest_complete(root) == good
    assert not (first.parent / "step_3.tmp").exists()


def test_prune_keeps_n(setup):
    root = setup[0].train.ckpt_dir
    for s in range(1, 6):
        _save(setup, s, keep=2)
    assert [p.name for p in list_complete(root)] == ["step_4", "step_5"]
    _save(setup, 6, keep=2, protect={"step_4"})
    assert [p.name for p in list_complete(root)] == ["step_4", "step_5", "step_6"]
    _save(setup, 7, keep=2)
    assert [p.name for p in list_complete(root)] == ["step_6", "step_7"]


def test_resave_same_step_keeps_existing(setup):
    path = _save(setup, 4)
    before = (path / COMPLETE).read_text()
    assert _save(setup, 4) == path and (path / COMPLETE).read_text() == before


def test_config_hash_mismatch_raises(setup, tmp_path):
    cfg, model, opt, scaler = setup
    path = _save(setup, 2)
    changed = dataclasses.replace(cfg, train=dataclasses.replace(cfg.train, lr_peak=1e-2))
    with pytest.raises(ConfigMismatchError, match="config hash"):
        load_checkpoint(path, model, opt, scaler, DIST, cfg=changed)
    with pytest.warns(UserWarning, match="config hash"):
        load_checkpoint(path, model, opt, scaler, DIST, cfg=changed, allow_config_change=True)
    # path / session keys are excluded from the hash
    moved = dataclasses.replace(
        cfg,
        train=dataclasses.replace(cfg.train, ckpt_dir=str(tmp_path / "x"), max_session_hours=3.0),
    )
    load_checkpoint(path, model, opt, scaler, DIST, cfg=moved)
    two = dataclasses.replace(DIST, world_size=2)
    with pytest.raises(ConfigMismatchError, match="world size"):
        load_checkpoint(path, model, opt, scaler, two, cfg=cfg)


def test_data_hash_mismatch_raises(setup):
    cfg, model, opt, scaler = setup
    path = _save(setup, 2, data_meta_sha256="aa" * 32)
    with pytest.raises(ConfigMismatchError, match="data meta"):
        load_checkpoint(path, model, opt, scaler, DIST, cfg=cfg, data_meta_sha256="bb" * 32)


def test_roundtrip_model_optimizer_state(setup):
    cfg, model, opt, scaler = setup
    path = _save(setup, 5)
    torch.manual_seed(99)
    model2 = EdgeLMForCausalLM(cfg.model)
    opt2 = build_optimizer(model2, cfg.train, torch.device("cpu"))
    state, data_state = load_checkpoint(path, model2, opt2, scaler, DIST, cfg=cfg)
    assert state == TrainState(step=5, tokens_seen=320)
    assert data_state == {"epoch": 0, "cursor": 20}
    assert model2.is_tied
    for (n1, p1), (n2, p2) in zip(
        model.state_dict().items(), model2.state_dict().items(), strict=True
    ):
        assert n1 == n2 and torch.equal(p1, p2)
    s1, s2 = opt.state_dict(), opt2.state_dict()
    assert s1["param_groups"] == s2["param_groups"]
    for k, v in s1["state"].items():
        for name, t in v.items():
            assert torch.equal(t, s2["state"][k][name]), (k, name)


def test_rng_restored(setup):
    cfg, model, opt, scaler = setup
    random.seed(1)
    np.random.seed(2)
    torch.manual_seed(3)
    path = _save(setup, 1)
    expected = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    # scramble every generator, then restore
    random.seed(10)
    np.random.seed(20)
    torch.manual_seed(30)
    load_checkpoint(path, model, opt, scaler, DIST, cfg=cfg)
    assert (random.random(), float(np.random.rand()), float(torch.rand(1))) == expected
