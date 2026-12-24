"""BPE tokenizer and HF files (edgelm.tokenizer)."""

from __future__ import annotations

import json
import random

import pytest
from synthetic import make_story

from edgelm.tokenizer.hf_files import write_hf_tokenizer_files
from edgelm.tokenizer.special_tokens import BOS_ID, EOS_ID, PAD_ID, SPECIAL_TOKENS
from edgelm.tokenizer.train_tokenizer import load_tokenizer, train_bpe


@pytest.fixture(scope="module")
def corpus() -> list[str]:
    rng = random.Random(3)
    return [make_story(rng) for _ in range(400)]


@pytest.fixture(scope="module")
def tok(corpus):
    return train_bpe(corpus, vocab_size=500, min_frequency=2)


def test_special_ids(tok):
    assert [tok.token_to_id(t) for t in SPECIAL_TOKENS] == [BOS_ID, EOS_ID, PAD_ID] == [0, 1, 2]
    assert tok.get_vocab_size() == 500


def test_roundtrip_ascii(tok):
    rng = random.Random(11)
    stories = [make_story(rng) for _ in range(200)]
    stories += ['He said, "Wait!" 3... 42 times;\n(ok) - [x] {y} #1 @2 $3 %4 ^5 &6 *7 ~8 `9 |0']
    stories += [
        "  leading and trailing spaces  ",
        "tabs\tand\nnewlines\n\n",
        "UPPER lower 0123456789",
    ]
    for s in stories:
        assert tok.decode(tok.encode(s).ids) == s


def test_bos_prepended(tok):
    ids = tok.encode("Once upon a time.").ids
    assert ids[0] == BOS_ID
    assert EOS_ID not in ids
    assert BOS_ID not in ids[1:]


def test_no_normalizer_and_gpt2_bytelevel(tok):
    j = json.loads(tok.to_str())
    assert j["normalizer"] is None
    assert j["pre_tokenizer"]["type"] == "ByteLevel"
    assert j["pre_tokenizer"]["use_regex"] is True
    assert j["pre_tokenizer"]["add_prefix_space"] is False
    assert j["decoder"]["type"] == "ByteLevel"


def test_training_is_deterministic(corpus, tok):
    again = train_bpe(corpus, vocab_size=500, min_frequency=2)
    assert again.to_str() == tok.to_str()


def test_hf_files_written(tok, tmp_path):
    write_hf_tokenizer_files(tok, tmp_path, model_max_length=512)
    cfg = json.loads((tmp_path / "tokenizer_config.json").read_text())
    assert cfg == {
        "add_bos_token": True,
        "add_eos_token": False,
        "bos_token": "<|bos|>",
        "clean_up_tokenization_spaces": False,
        "eos_token": "<|eos|>",
        "model_max_length": 512,
        "pad_token": "<|pad|>",
        "tokenizer_class": "PreTrainedTokenizerFast",
    }
    stm = json.loads((tmp_path / "special_tokens_map.json").read_text())
    assert stm == {"bos_token": "<|bos|>", "eos_token": "<|eos|>", "pad_token": "<|pad|>"}
    assert load_tokenizer(tmp_path).to_str() == tok.to_str()


def test_autotokenizer_loads_and_matches(tok, tmp_path):
    pytest.importorskip("transformers")
    from transformers import AutoTokenizer

    from edgelm.tokenizer.hf_files import autotokenizer_parity

    write_hf_tokenizer_files(tok, tmp_path)
    hf = AutoTokenizer.from_pretrained(str(tmp_path))
    assert (hf.bos_token_id, hf.eos_token_id, hf.pad_token_id) == (0, 1, 2)
    rng = random.Random(5)
    texts = [make_story(rng) for _ in range(100)]
    result = autotokenizer_parity(tmp_path, texts)
    assert result["n_mismatch"] == 0, result["first_mismatch"]
    ids = hf(texts[0])["input_ids"]
    assert hf.decode(ids, skip_special_tokens=True) == texts[0]
