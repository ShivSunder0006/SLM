"""Phase 8 perplexity protocols: token accounting, sliding window, BPB, llama.cpp chunking."""

from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from eval_helpers import docs_to_arrays, make_eval_data  # noqa: E402

from edgelm.evaluation.perplexity import (  # noqa: E402
    doc_level_nll,
    doc_text_bytes,
    doc_windows,
    hf_causal_lm_bpb,
    llamacpp_protocol_ppl,
    per_position_loss,
    token_byte_lengths,
    worst_docs,
)
from edgelm.tokenizer.special_tokens import BOS_ID, EOS_ID  # noqa: E402

V = 64


class ConstModel(torch.nn.Module):
    """Logits that ignore the input: zeros, plus optional boosts per token id."""

    def __init__(self, vocab: int = V, boosts: dict[int, float] | None = None):
        super().__init__()
        self.row = torch.zeros(vocab)
        for t, b in (boosts or {}).items():
            self.row[t] = b
        self.seen: list[torch.Tensor] = []

    def forward(self, x):
        self.seen.append(x.clone())
        return self.row.expand(*x.shape, -1).clone(), None


class BigramModel(torch.nn.Module):
    """Logits depend only on the current token: any window gives the same per-token NLL."""

    def __init__(self, vocab: int = V, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.table = torch.randn(vocab, vocab, generator=g)

    def forward(self, x):
        return self.table[x], None


def random_docs(n_docs: int, rng: np.random.Generator, lo: int = 1, hi: int = 40) -> list:
    return [
        [BOS_ID, *rng.integers(3, V, size=int(rng.integers(lo, hi + 1))).tolist(), EOS_ID]
        for _ in range(n_docs)
    ]


def direct_nll(table: torch.Tensor, doc: list[int]) -> float:
    """Sum over targets 1..L-1 of -log p(t_i | t_{i-1}) under a bigram table."""
    logp = torch.log_softmax(table.double(), dim=-1)
    return float(sum(-logp[doc[i - 1], doc[i]] for i in range(1, len(doc))))


def test_uniform_logits_ppl_equals_vocab():
    tokens, offsets = docs_to_arrays(random_docs(9, np.random.default_rng(0)))
    r = doc_level_nll(
        ConstModel(), tokens, offsets, np.ones(len(offsets), np.int64), max_len=16, stride=8
    )
    assert r["ppl"] == pytest.approx(V, rel=1e-6)
    assert r["nll_per_token"] == pytest.approx(math.log(V))
    long = np.random.default_rng(1).integers(3, V, size=200)
    assert llamacpp_protocol_ppl(ConstModel(), long, n_ctx=32)["ppl"] == pytest.approx(V)


@pytest.mark.parametrize(
    "n,max_len,stride",
    [(2, 8, 4), (9, 8, 4), (10, 8, 4), (57, 8, 3), (513, 512, 256), (1300, 512, 256), (40, 8, 8)],
)
def test_doc_windows_cover_each_target_once(n, max_len, stride):
    scored = []
    for b, e, s in doc_windows(n, max_len, stride):
        assert 0 <= b < s <= e <= n - 1 and e - b <= max_len
        if b > 0:
            assert s - b >= max_len - stride + 1  # enough context for the first new target
        scored.extend(range(s, e + 1))
    assert scored == list(range(1, n))


def test_sliding_window_scores_each_token_once():
    rng = np.random.default_rng(2)
    docs = random_docs(5, rng, 1, 10) + [random_docs(1, rng, 150, 150)[0]]  # one long doc
    tokens, offsets = docs_to_arrays(docs)
    model = BigramModel()
    r = doc_level_nll(
        model, tokens, offsets, np.ones(len(docs), np.int64), max_len=16, stride=5, batch_size=4
    )
    assert r["n_targets"] == sum(len(d) - 1 for d in docs)
    assert r["n_windows"] > len(docs)  # the long doc needed several windows
    for d, doc in enumerate(docs):
        assert r["per_doc_targets"][d] == len(doc) - 1
        assert r["per_doc_nll"][d] == pytest.approx(direct_nll(model.table, doc), rel=1e-5)


def test_window_order_and_batch_size_do_not_change_the_result():
    rng = np.random.default_rng(3)
    tokens, offsets = docs_to_arrays(random_docs(11, rng, 1, 60))
    nb = np.ones(len(offsets), np.int64)
    a = doc_level_nll(BigramModel(), tokens, offsets, nb, max_len=16, stride=8, batch_size=1)
    b = doc_level_nll(BigramModel(), tokens, offsets, nb, max_len=16, stride=8, batch_size=7)
    np.testing.assert_allclose(a["per_doc_nll"], b["per_doc_nll"], rtol=1e-6)


def test_bos_not_target_eos_is_target():
    docs = random_docs(6, np.random.default_rng(4))
    tokens, offsets = docs_to_arrays(docs)
    boost = 5.0
    model = ConstModel(boosts={BOS_ID: boost, EOS_ID: boost})
    r = doc_level_nll(model, tokens, offsets, np.ones(len(docs), np.int64), max_len=16, stride=8)
    log_z = math.log(V - 2 + 2 * math.exp(boost))
    n_targets = sum(len(d) - 1 for d in docs)  # BOS excluded, EOS included
    n_eos = len(docs)  # bodies never contain BOS or EOS
    assert r["n_targets"] == n_targets
    assert r["nll_sum"] == pytest.approx(n_targets * log_z - n_eos * boost, rel=1e-6)


def test_bpb_formula():
    docs = random_docs(4, np.random.default_rng(5))
    tokens, offsets = docs_to_arrays(docs)
    nbytes = np.array([10, 20, 30, 40], dtype=np.int64)
    r = doc_level_nll(ConstModel(), tokens, offsets, nbytes, max_len=16, stride=8)
    assert r["n_bytes"] == 100
    assert r["bpb"] == pytest.approx(r["nll_sum"] / math.log(2) / 100)
    assert r["bpb"] == pytest.approx(r["n_targets"] * math.log2(V) / 100)


def test_llamacpp_protocol_chunking():
    n_ctx = 16
    ids = np.random.default_rng(6).integers(3, V, size=5 * n_ctx + 7)
    ids[0] = BOS_ID
    model = ConstModel()
    r = llamacpp_protocol_ppl(model, ids, n_ctx=n_ctx, batch_size=2)
    assert r["n_chunks"] == 5  # the 7-token tail is never scored
    assert r["n_scored"] == 5 * (n_ctx - n_ctx // 2 - 1)
    seen = torch.cat(model.seen).numpy()
    assert seen.shape == (5, n_ctx)
    assert (seen[:, 0] == BOS_ID).all()  # every chunk starts with BOS
    for c in range(5):
        np.testing.assert_array_equal(seen[c, 1:], ids[c * n_ctx + 1 : (c + 1) * n_ctx])
    with pytest.raises(ValueError):
        llamacpp_protocol_ppl(model, ids[: 2 * n_ctx - 1], n_ctx=n_ctx)


def test_llamacpp_protocol_scores_second_half_with_original_targets():
    n_ctx = 8
    ids = np.random.default_rng(7).integers(3, V, size=3 * n_ctx)
    model = BigramModel()
    r = llamacpp_protocol_ppl(model, ids, n_ctx=n_ctx)
    logp = torch.log_softmax(model.table.double(), -1)
    expected = [
        -logp[ids[c * n_ctx + j], ids[c * n_ctx + j + 1]]
        for c in range(3)
        for j in range(n_ctx // 2, n_ctx - 1)
    ]
    assert r["nll_per_token"] == pytest.approx(float(np.mean(expected)), rel=1e-6)


def test_per_position_loss_shape_and_values():
    docs = random_docs(5, np.random.default_rng(8), 1, 30)
    tokens, offsets = docs_to_arrays(docs)
    means = per_position_loss(ConstModel(), tokens, offsets, max_len=16)
    assert means.shape == (16,)
    reached = means[~np.isnan(means)]
    np.testing.assert_allclose(reached, math.log(V))
    assert np.isnan(means).sum() == 16 - min(16, max(len(d) for d in docs) - 1)


def test_worst_docs_order():
    w = worst_docs(np.array([1.0, 9.0, 6.0, 9.0]), np.array([1, 3, 1, 3]), k=3)
    assert [x["doc"] for x in w] == [2, 1, 3]
    assert w[0]["nll_per_token"] == 6.0


def test_token_byte_lengths_match_utf8(tmp_path):
    from tokenizers import Tokenizer

    data = make_eval_data(tmp_path, n_train=80, n_val=6, n_test=6)
    tok = Tokenizer.from_file(str(data / "tokenizer" / "tokenizer.json"))
    lens = token_byte_lengths(tok)
    assert lens[BOS_ID] == lens[EOS_ID] == 0
    text = "A caf\u00e9 story \u201cwith quotes\u201d.\nNew line."
    ids = tok.encode(text).ids
    assert int(lens[ids].sum()) == len(text.encode("utf-8"))
    from edgelm.data.shards import open_shard, read_offsets

    tokens = open_shard(data / "val.bin")
    offsets = read_offsets(data / "val.bin")
    nb = doc_text_bytes(tokens, offsets, lens)
    for d in range(len(offsets)):
        end = offsets[d + 1] if d + 1 < len(offsets) else len(tokens)
        story = tok.decode(tokens[offsets[d] : end].tolist())
        assert nb[d] == len(story.encode("utf-8"))


def test_hf_baseline_bpb_accounting():
    class FakeTok:
        eos_token_id = 1
        bos_token_id = None

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [3 + (ord(c) % 50) for c in text]}

    class FakeHF(torch.nn.Module):
        def forward(self, input_ids, attention_mask):
            return (torch.zeros(*input_ids.shape, V),)

    texts = ["abc", "hello there", "\u00e9"]
    r = hf_causal_lm_bpb(FakeHF(), FakeTok(), texts, batch_size=2)
    n_targets = sum(len(t) + 1 for t in texts)  # text tokens + EOS
    n_bytes = sum(len(t.encode()) for t in texts)
    assert r["n_targets"] == n_targets and r["n_bytes"] == n_bytes
    assert r["bpb"] == pytest.approx(n_targets * math.log2(V) / n_bytes)
