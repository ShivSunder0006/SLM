"""Special tokens. Their ids are fixed project-wide (docs/architecture_spec.md §6)."""

BOS = "<|bos|>"
EOS = "<|eos|>"
PAD = "<|pad|>"

BOS_ID = 0
EOS_ID = 1
PAD_ID = 2

SPECIAL_TOKENS: tuple[str, ...] = (BOS, EOS, PAD)  # order == ids 0, 1, 2
