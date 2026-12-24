"""P4-AC3: packed data stream (no repeats, full coverage, exact resume)."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from edgelm.data.loader import PackedDataStream, fixed_eval_batches  # noqa: E402

T = 8


def _tokens(n_chunks: int, extra: int = 1) -> np.ndarray:
    # token value == its position, so x[:, 0] // T recovers the chunk id
    return np.arange(n_chunks * T + extra, dtype=np.int64)


def _streams(tokens, world=2, micro=3, seed=7):
    return [PackedDataStream(tokens, T, micro, r, world, seed) for r in range(world)]


def _chunk_ids(x: torch.Tensor) -> list[int]:
    return (x[:, 0] // T).tolist()


def _one_epoch(streams) -> list[int]:
    ids = []
    for _ in range(streams[0].chunks_per_epoch // streams[0].block):
        for s in streams:
            x, _ = s.next_batch()
            ids.extend(_chunk_ids(x))
    return ids


def test_epoch_no_repeats_across_ranks():
    streams = _streams(_tokens(100))
    ids = _one_epoch(streams)
    assert len(ids) == len(set(ids)) == streams[0].chunks_per_epoch
    assert all(s.epoch == 0 for s in streams)


def test_epoch_covers_all_full_blocks():
    n_chunks = 100
    streams = _streams(_tokens(n_chunks), world=2, micro=3)  # block 6 -> 96 used, 4 dropped
    s0 = streams[0]
    assert s0.n_chunks == n_chunks and s0.chunks_per_epoch == 96
    ids = _one_epoch(streams)
    assert set(ids) == set(s0.epoch_indices(0).tolist())
    full = np.random.default_rng(7).permutation(n_chunks)
    assert ids == [int(i) for i in full[:96]]  # rank-major within each block, cursor order


def test_state_roundtrip_continues_identically():
    tokens = _tokens(50)
    a = PackedDataStream(tokens, T, 2, 1, 2, seed=3)
    for _ in range(17):  # crosses an epoch boundary (12 steps per epoch)
        a.next_batch()
    state = a.state_dict()
    expected = [a.next_batch() for _ in range(20)]
    b = PackedDataStream(tokens, T, 2, 1, 2, seed=3)
    b.load_state_dict(state)
    got = [b.next_batch() for _ in range(20)]
    for (xe, ye), (xg, yg) in zip(expected, got, strict=True):
        assert torch.equal(xe, xg) and torch.equal(ye, yg)
    assert a.state_dict() == b.state_dict()


def test_epoch_rollover_new_permutation():
    streams = _streams(_tokens(60), world=2, micro=3)
    first = _one_epoch(streams)
    assert streams[0].state_dict() == {"epoch": 0, "cursor": 60}
    second = _one_epoch(streams)
    assert streams[0].epoch == 1
    assert sorted(first) == sorted(second) and first != second
    perm1 = np.random.default_rng(7 + 1).permutation(60)
    assert second == [int(i) for i in perm1[:60]]
    assert streams[0].epoch_float == pytest.approx(2.0)


def test_xy_shift():
    tokens = _tokens(20)
    s = PackedDataStream(tokens, T, 4, 0, 1, seed=0)
    x, y = s.next_batch()
    assert x.shape == y.shape == (4, T) and x.dtype == y.dtype == torch.int64
    assert torch.equal(y[:, :-1], x[:, 1:])
    for row_x, row_y in zip(x, y, strict=True):
        i = int(row_x[0]) // T
        assert row_x.tolist() == tokens[i * T : i * T + T].tolist()
        assert row_y.tolist() == tokens[i * T + 1 : i * T + T + 1].tolist()


def test_uint16_memmap_input(tmp_path):
    path = tmp_path / "t.bin"
    np.arange(1000, dtype="<u2").tofile(path)
    mm = np.memmap(path, dtype="<u2", mode="r")
    x, y = PackedDataStream(mm, T, 2, 0, 1, seed=0).next_batch()
    assert x.dtype == torch.int64 and int(y[0, 0]) == int(x[0, 1])


def test_fixed_eval_batches_rank_strided():
    tokens = _tokens(40)
    per_rank = [fixed_eval_batches(tokens, T, 3, 2, r, 2) for r in range(2)]
    ids = [i for batches in per_rank for x, _ in batches for i in _chunk_ids(x)]
    assert sorted(ids) == list(range(12))  # first 2*3*2 chunks, each exactly once
    assert _chunk_ids(per_rank[1][0][0]) == [3, 4, 5]
    again = fixed_eval_batches(tokens, T, 3, 2, 1, 2)
    assert all(torch.equal(a[0], b[0]) for a, b in zip(again, per_rank[1], strict=True))
    with pytest.raises(ValueError, match="eval needs"):
        fixed_eval_batches(tokens, T, 10, 3, 0, 2)


def test_invalid_inputs():
    with pytest.raises(ValueError, match="fewer than one block"):
        PackedDataStream(_tokens(5), T, 4, 0, 2, seed=0)
    with pytest.raises(ValueError, match="rank"):
        PackedDataStream(_tokens(50), T, 2, 2, 2, seed=0)
    s = PackedDataStream(_tokens(50), T, 2, 0, 2, seed=0)
    with pytest.raises(ValueError, match="invalid"):
        s.load_state_dict({"epoch": 0, "cursor": 3})  # not a multiple of the block
