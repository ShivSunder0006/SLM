"""Byte-level BPE tokenizer (llama.cpp-compatible settings; see docs/architecture_spec.md §6).

- pre-tokenizer: ByteLevel(add_prefix_space=False, use_regex=True), i.e. the GPT-2 regex
- decoder: ByteLevel
- NO normalizer (llama.cpp's gpt-2 pre-tokenizer applies none)
- special tokens <|bos|>, <|eos|>, <|pad|> first, so their ids are 0, 1, 2
- post-processor: TemplateProcessing(single="<|bos|> $A"), so encode() prepends BOS

Requires tokenizers < 1.0: v1 removed ``pre_tokenizers.ByteLevel`` (see docs/decisions.md).
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers

from edgelm.tokenizer.special_tokens import BOS, BOS_ID, SPECIAL_TOKENS


def train_bpe(texts: Iterable[str], vocab_size: int = 8192, min_frequency: int = 2) -> Tokenizer:
    """Train the project BPE tokenizer on ``texts`` (pass TRAIN-split text only)."""
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=list(SPECIAL_TOKENS),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(texts, trainer=trainer)
    tok.post_processor = processors.TemplateProcessing(
        single=f"{BOS} $A", special_tokens=[(BOS, BOS_ID)]
    )
    for i, name in enumerate(SPECIAL_TOKENS):
        if tok.token_to_id(name) != i:
            raise RuntimeError(f"special token {name} has id {tok.token_to_id(name)}, expected {i}")
    return tok


def load_tokenizer(directory: Path) -> Tokenizer:
    """Load ``tokenizer.json`` from ``directory``."""
    return Tokenizer.from_file(str(Path(directory) / "tokenizer.json"))
