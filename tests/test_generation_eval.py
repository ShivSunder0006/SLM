"""Phase 8 generations: seeded reproducibility, EOS flag, summary, test access log."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from model_helpers import tiny_cfg  # noqa: E402

from edgelm.evaluation.generation_eval import (  # noqa: E402
    DEFAULT_MODES,
    run_generations,
    sample_seed,
    summarize,
)
from edgelm.tokenizer.special_tokens import BOS_ID, EOS_ID  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def load_evaluate():
    spec = importlib.util.spec_from_file_location("evaluate_cli", REPO / "scripts/evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["evaluate_cli"] = mod
    spec.loader.exec_module(mod)
    return mod


class CharTok:
    """Toy tokenizer: one id per character (3 + ord % 500), BOS prepended like the real one."""

    class _Enc:
        def __init__(self, ids):
            self.ids = ids

    def encode(self, text):
        return self._Enc([BOS_ID] + [3 + ord(c) % 500 for c in text])

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(97 + (i % 26)) for i in ids if not (skip_special_tokens and i < 3))


class FixedModel(torch.nn.Module):
    """Always puts all probability on one token."""

    def __init__(self, token: int, vocab: int = 512):
        super().__init__()
        self.token, self.vocab = token, vocab
        self.config = type("C", (), {"max_seq_len": 64})()

    def forward(self, x):
        logits = torch.full((*x.shape, self.vocab), -1e4)
        logits[..., self.token] = 0.0
        return logits, None


def tiny_model(seed: int = 0):
    from edgelm.model.transformer import EdgeLMForCausalLM

    torch.manual_seed(seed)
    model = EdgeLMForCausalLM(tiny_cfg())
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" not in name:
                p.normal_(0.0, 0.3)
    return model.eval()


PROMPTS = [{"id": "h01", "prompt": "Once there was"}, {"id": "v01", "prompt": "The dog ran."}]


def test_seeded_reproducible():
    model = tiny_model()
    kw = dict(max_new_tokens=12, device="cpu")
    a = run_generations(model, CharTok(), PROMPTS, **kw)
    b = run_generations(tiny_model(), CharTok(), PROMPTS, **kw)
    assert a == b
    assert len(a) == len(DEFAULT_MODES) * len(PROMPTS)
    by = {(g["mode"], g["seed"], g["prompt_id"]): g for g in a}
    assert by[("sampled", 0, "h01")]["sample_seed"] == sample_seed(0, 0)
    assert by[("sampled", 2, "v01")]["sample_seed"] == sample_seed(2, 1)
    assert by[("greedy", None, "h01")]["sample_seed"] is None
    sampled = [by[("sampled", s, "h01")]["text"] for s in (0, 1, 2)]
    assert len(set(sampled)) > 1  # different seeds give different samples
    # A sample depends only on (seed, prompt index), not on the modes that ran before it.
    alone = run_generations(model, CharTok(), PROMPTS, modes=[("sampled", 1)], **kw)
    assert [g["text"] for g in alone] == [by[("sampled", 1, p["id"])]["text"] for p in PROMPTS]


def test_hit_eos_flag():
    eos = run_generations(FixedModel(EOS_ID), CharTok(), PROMPTS, max_new_tokens=10)
    assert all(g["hit_eos"] and g["n_tokens"] == 1 and g["text"] == "" for g in eos)
    never = run_generations(FixedModel(7), CharTok(), PROMPTS, max_new_tokens=10)
    assert all(not g["hit_eos"] and g["n_tokens"] == 10 for g in never)


def test_summarize_per_mode():
    gens = run_generations(FixedModel(7), CharTok(), PROMPTS, max_new_tokens=5)
    s = summarize(gens)
    assert set(s) == {"greedy", "sampled_seed0", "sampled_seed1", "sampled_seed2", "sampled_all"}
    assert s["greedy"]["n"] == 2 and s["sampled_all"]["n"] == 6
    assert s["greedy"]["eos_rate"] == 0.0 and s["greedy"]["mean_tokens"] == 5.0


def test_test_access_log_refuses_second_run(tmp_path):
    ev = load_evaluate()
    log = tmp_path / "test_access_log.json"
    info = {"sha256": "ab" * 32, "step": 10, "config_hash": "c" * 64}
    i0 = ev.open_test_access(log, "m", tmp_path, info, tmp_path / "o.json", False, "evaluate")
    ev.close_test_access(log, i0, "completed", {"test_doc_ppl": 3.0})
    with pytest.raises(ev.EvalError, match="already evaluated"):
        ev.open_test_access(log, "m", tmp_path, info, tmp_path / "o.json", False, "evaluate")
    other = dict(info, sha256="cd" * 32)  # a different checkpoint is allowed
    ev.open_test_access(log, "p", tmp_path, other, tmp_path / "o.json", False, "scaling")
    i2 = ev.open_test_access(log, "m", tmp_path, info, tmp_path / "o.json", True, "evaluate")
    entries = ev.read_access_log(log)["entries"]
    assert [e["forced"] for e in entries] == [False, False, True]
    assert entries[0]["status"] == "completed" and entries[i2]["status"] == "started"
