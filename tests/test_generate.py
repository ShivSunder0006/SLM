"""Reference generation (P3-AC5)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from model_helpers import build_ours, tiny_cfg  # noqa: E402

from edgelm.inference.generate import _filter_logits, generate  # noqa: E402


def test_greedy_matches_hf_generate():
    pytest.importorskip("transformers")
    from model_helpers import build_hf

    cfg = tiny_cfg()
    ours = build_ours(cfg, seed=20)
    hf = build_hf(cfg)
    hf.load_state_dict(ours.state_dict(), strict=True)
    prompt = torch.tensor([[0, 17, 99, 250, 31]])
    mine = generate(ours, prompt, max_new_tokens=32, greedy=True, eos_id=1)
    theirs = hf.generate(
        prompt,
        attention_mask=torch.ones_like(prompt),
        max_new_tokens=32,
        do_sample=False,
        eos_token_id=1,
        pad_token_id=2,
    )
    assert mine.tolist() == theirs.tolist()
    assert mine.shape[1] > prompt.shape[1]


class _Fixed(torch.nn.Module):
    """Stub model whose next token is always ``token``."""

    def __init__(self, token: int, vocab: int = 16, max_seq_len: int = 8):
        super().__init__()
        self.token, self.vocab = token, vocab
        self.config = tiny_cfg(vocab_size=vocab, max_seq_len=max_seq_len)
        self.seen_lengths: list[int] = []

    def forward(self, ids):
        self.seen_lengths.append(ids.shape[1])
        logits = torch.full((ids.shape[0], ids.shape[1], self.vocab), -10.0)
        logits[..., self.token] = 10.0
        return logits, None


def test_eos_stops():
    out = generate(_Fixed(token=1), torch.tensor([[0, 5]]), max_new_tokens=10, greedy=True)
    assert out.tolist() == [[0, 5, 1]]
    out = generate(_Fixed(token=7), torch.tensor([[0, 5]]), max_new_tokens=4, greedy=True)
    assert out.tolist() == [[0, 5, 7, 7, 7, 7]]


def test_context_truncated_to_max_seq_len():
    m = _Fixed(token=7, max_seq_len=8)
    generate(m, torch.zeros(1, 20, dtype=torch.long), max_new_tokens=3, greedy=True)
    assert m.seen_lengths == [8, 8, 8]


def test_seeded_sampling_reproducible():
    model = build_ours(tiny_cfg(), seed=21)
    prompt = torch.tensor([[0, 3, 4]])

    def run(seed):
        g = torch.Generator().manual_seed(seed)
        return generate(model, prompt, 24, temperature=1.0, top_k=50, top_p=0.95, generator=g)

    assert run(123).tolist() == run(123).tolist()
    assert any(run(123).tolist() != run(s).tolist() for s in (1, 2, 3))


def test_filter_top_k_and_top_p():
    logits = torch.log(torch.tensor([[0.5, 0.3, 0.15, 0.05]]))
    k2 = _filter_logits(logits, top_k=2, top_p=None)
    assert torch.isinf(k2[0, 2:]).all() and torch.isfinite(k2[0, :2]).all()
    p = _filter_logits(logits, top_k=None, top_p=0.7)  # 0.5 < 0.7, 0.8 crosses: keep 2
    assert torch.isfinite(p[0, :2]).all() and torch.isinf(p[0, 2:]).all()
    p1 = _filter_logits(logits, top_k=None, top_p=0.1)  # always keep the top token
    assert torch.isfinite(p1[0, 0]) and torch.isinf(p1[0, 1:]).all()


def test_rejects_bad_inputs():
    m = _Fixed(token=3)
    with pytest.raises(ValueError, match="1, T"):
        generate(m, torch.zeros(2, 3, dtype=torch.long), 1)
    with pytest.raises(ValueError, match="temperature"):
        generate(m, torch.zeros(1, 3, dtype=torch.long), 1, temperature=0.0)
