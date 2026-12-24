"""Parse and normalize raw TinyStories text.

normalize_story:
1. Fix known mojibake (UTF-8 bytes decoded as cp1252/latin-1, e.g. ``â€™`` -> ``'``).
2. Unicode NFC.
3. Map curly quotes, dashes, ellipses and unusual spaces to ASCII; drop zero-width characters.
4. Normalize line endings, collapse runs of spaces/tabs, trim spaces around newlines, collapse
   blank lines so paragraphs are separated by a single ``\\n``, strip.

Stories that still contain characters outside printable ASCII + ``\\n`` are rejected by
``is_allowed_charset`` (the pipeline aborts if that would drop more than 1%).
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator
from pathlib import Path

DELIMITER = "<|endoftext|>"

# Multi-character mojibake sequences, applied longest first.
MOJIBAKE: dict[str, str] = {
    "\u00e2\u20ac\u2122": "'",  # â€™  right single quote
    "\u00e2\u20ac\u02dc": "'",  # â€˜  left single quote
    "\u00e2\u20ac\u0153": '"',  # â€œ  left double quote
    "\u00e2\u20ac\u009d": '"',  # â€\x9d right double quote
    "\u00e2\u20ac\u201d": "-",  # â€”  em dash
    "\u00e2\u20ac\u201c": "-",  # â€“  en dash
    "\u00e2\u20ac\u00a6": "...",  # â€¦  ellipsis
    "\u00c2\u00a0": " ",  # Â + nbsp
}
_MOJIBAKE_ORDER = sorted(MOJIBAKE, key=len, reverse=True)

# Single-character mappings to ASCII (str.translate table).
_CHAR_MAP: dict[int, str] = {}
for _chars, _repl in (
    ("\u2018\u2019\u201a\u201b\u2032\u02bc", "'"),
    ("\u201c\u201d\u201e\u201f\u2033", '"'),
    ("\u2010\u2011\u2012\u2013\u2014\u2015\u2212", "-"),
    ("\u2026", "..."),
    ("\u00a0\u2002\u2003\u2009\u200a\u202f\t", " "),
    ("\u200b\u200c\u200d\u2060\ufeff", ""),
):
    for _c in _chars:
        _CHAR_MAP[ord(_c)] = _repl

_SPACES = re.compile(r" {2,}")
_SPACE_AROUND_NL = re.compile(r" *\n *")
_MULTI_NL = re.compile(r"\n{2,}")
_DISALLOWED = re.compile(r"[^\x20-\x7e\n]")


def iter_stories(path: Path) -> Iterator[str]:
    """Yield raw stories from a TinyStories file, split on the ``<|endoftext|>`` delimiter.

    The delimiter normally sits on its own line; an inline delimiter also splits. Stories that
    are empty after stripping are skipped.
    """
    buf: list[str] = []
    with open(path, encoding="utf-8", errors="replace", newline="") as f:
        for line in f:
            if DELIMITER in line:
                parts = line.split(DELIMITER)
                buf.append(parts[0])
                for part in parts[1:]:
                    story = "".join(buf)
                    if story.strip():
                        yield story
                    buf = [part]
            else:
                buf.append(line)
    story = "".join(buf)
    if story.strip():
        yield story


def normalize_story(text: str) -> str:
    """Normalize one story (see module docstring)."""
    for bad in _MOJIBAKE_ORDER:
        if bad in text:
            text = text.replace(bad, MOJIBAKE[bad])
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_CHAR_MAP)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _SPACES.sub(" ", text)
    text = _SPACE_AROUND_NL.sub("\n", text)
    text = _MULTI_NL.sub("\n", text)
    return text.strip()


def is_allowed_charset(text: str) -> bool:
    """True if ``text`` contains only printable ASCII (0x20-0x7E) and ``\\n``."""
    return _DISALLOWED.search(text) is None


def disallowed_chars(text: str) -> list[str]:
    """Sorted unique disallowed characters in ``text`` (for drop reports)."""
    return sorted(set(_DISALLOWED.findall(text)))
