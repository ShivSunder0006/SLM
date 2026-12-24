"""Packed, permuted, rank-sharded training stream over a uint16 token shard.

The shard is one long token stream (documents are ``[BOS] story [EOS]`` back to back), cut into
chunks of ``seq_len + 1`` tokens: chunk ``i`` is ``tokens[i*T : i*T + T + 1]``, so input and
target overlap by ``T`` and chunks may cross document boundaries. Documents longer than the
context are therefore split over consecutive chunks, never truncated.

Order: epoch ``e`` visits chunks in ``np.random.default_rng(seed + e).permutation(n_chunks)``,
truncated to a whole number of ``world_size * micro_batch_size`` blocks (the remainder, a
different set of chunks each epoch, is skipped). One global micro-step consumes one block: rank
``r`` takes the ``micro_batch_size`` chunks at ``cursor + r * micro_batch_size``, then the shared
cursor advances by a block. The state is just ``{epoch, cursor}`` (identical on every rank), so
resuming is O(1) and exact.
"""

from __future__ import annotations

import numpy as np
import torch

__all__ = ["PackedDataStream", "fixed_eval_batches"]


def _chunk_batch(tokens: np.ndarray, idx: np.ndarray, seq_len: int) -> tuple[torch.Tensor, ...]:
    rows = np.stack([np.asarray(tokens[i * seq_len : i * seq_len + seq_len + 1]) for i in idx])
    rows = torch.from_numpy(rows.astype(np.int64))
    return rows[:, :-1].contiguous(), rows[:, 1:].contiguous()


class PackedDataStream:
    def __init__(
        self,
        tokens: np.ndarray,
        seq_len: int,
        micro_batch_size: int,
        rank: int,
        world_size: int,
        seed: int,
    ) -> None:
        if seq_len < 1 or micro_batch_size < 1 or world_size < 1:
            raise ValueError("seq_len, micro_batch_size and world_size must be >= 1")
        if not 0 <= rank < world_size:
            raise ValueError(f"rank {rank} out of range for world_size {world_size}")
        self.tokens = tokens
        self.seq_len = seq_len
        self.micro_batch_size = micro_batch_size
        self.rank = rank
        self.world_size = world_size
        self.seed = seed
        self.n_chunks = (len(tokens) - 1) // seq_len if len(tokens) > 0 else 0
        self.block = world_size * micro_batch_size
        self.chunks_per_epoch = (self.n_chunks // self.block) * self.block
        if self.chunks_per_epoch == 0:
            raise ValueError(
                f"shard of {len(tokens)} tokens has {self.n_chunks} chunks of {seq_len + 1}, "
                f"fewer than one block of world_size*micro_batch_size = {self.block}"
            )
        self.epoch = 0
        self.cursor = 0
        self._perm_epoch: int | None = None
        self._perm: np.ndarray | None = None

    def _permutation(self, epoch: int) -> np.ndarray:
        if self._perm_epoch != epoch:
            perm = np.random.default_rng(self.seed + epoch).permutation(self.n_chunks)
            self._perm = perm[: self.chunks_per_epoch]
            self._perm_epoch = epoch
        assert self._perm is not None
        return self._perm

    def epoch_indices(self, epoch: int) -> np.ndarray:
        """All chunk ids visited in ``epoch``, in global order."""
        return self._permutation(epoch).copy()

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        """This rank's ``(x, y)`` for the next global micro-step, each ``LongTensor[B, T]``."""
        if self.cursor + self.block > self.chunks_per_epoch:
            self.epoch += 1
            self.cursor = 0
        perm = self._permutation(self.epoch)
        start = self.cursor + self.rank * self.micro_batch_size
        idx = perm[start : start + self.micro_batch_size]
        self.cursor += self.block
        return _chunk_batch(self.tokens, idx, self.seq_len)

    @property
    def epoch_float(self) -> float:
        return self.epoch + self.cursor / self.chunks_per_epoch

    def state_dict(self) -> dict[str, int]:
        return {"epoch": int(self.epoch), "cursor": int(self.cursor)}

    def load_state_dict(self, state: dict[str, int]) -> None:
        epoch, cursor = int(state["epoch"]), int(state["cursor"])
        if epoch < 0 or cursor < 0 or cursor > self.chunks_per_epoch or cursor % self.block:
            raise ValueError(
                f"data state {state} is invalid for chunks_per_epoch={self.chunks_per_epoch} "
                f"and block={self.block} (did seq_len, micro_batch_size or world_size change?)"
            )
        self.epoch, self.cursor = epoch, cursor


def fixed_eval_batches(
    tokens: np.ndarray,
    seq_len: int,
    batch: int,
    n_batches: int,
    rank: int,
    world: int,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """The first ``n_batches * batch * world`` chunks, unpermuted, rank-strided per batch.

    Batch ``b`` on rank ``r`` holds chunks ``(b*world + r)*batch ... + batch - 1``, so the ranks
    together cover every one of those chunks exactly once and every eval sees the same tokens.
    """
    n_chunks = (len(tokens) - 1) // seq_len if len(tokens) > 0 else 0
    needed = n_batches * batch * world
    if needed > n_chunks:
        raise ValueError(
            f"eval needs {needed} chunks ({n_batches} batches x {batch} x {world} ranks), "
            f"the shard has {n_chunks}"
        )
    out = []
    for b in range(n_batches):
        first = (b * world + rank) * batch
        out.append(_chunk_batch(tokens, np.arange(first, first + batch), seq_len))
    return out
