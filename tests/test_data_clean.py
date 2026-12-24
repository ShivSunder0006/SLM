"""Parsing and normalization (edgelm.data.clean)."""

from __future__ import annotations

from edgelm.data.clean import (
    disallowed_chars,
    is_allowed_charset,
    iter_stories,
    normalize_story,
)


def test_normalize_mojibake():
    assert normalize_story("Tom\u00e2\u20ac\u2122s ball") == "Tom's ball"
    assert normalize_story("\u00e2\u20ac\u0153Hi!\u00e2\u20ac\u009d") == '"Hi!"'
    assert normalize_story("wait\u00e2\u20ac\u00a6 now") == "wait... now"
    assert normalize_story("big\u00e2\u20ac\u201dsmall") == "big-small"


def test_normalize_quotes_to_ascii():
    text = "\u201cHello,\u201d she said. \u2018It\u2019s fun\u2026\u2019 \u2014 yes \u2013 no"
    out = normalize_story(text)
    assert out == "\"Hello,\" she said. 'It's fun...' - yes - no"
    assert is_allowed_charset(out)


def test_normalize_nfc():
    decomposed = "cafe\u0301"  # e + combining acute
    assert normalize_story(decomposed) == "caf\u00e9"


def test_whitespace_collapse_keeps_newlines():
    text = "  One   day,\t\tTom ran.  \r\n\r\n\n  He   smiled.  \nThe end. \u00a0 "
    assert normalize_story(text) == "One day, Tom ran.\nHe smiled.\nThe end."


def test_charset_filter():
    assert is_allowed_charset("Tom ran 3 times!\nThe end.")
    assert not is_allowed_charset("A caf\u00e9.")
    assert not is_allowed_charset("tab\there")
    assert not is_allowed_charset("emoji \U0001f600")
    assert disallowed_chars("caf\u00e9 \u00e9 \U0001f600") == ["\u00e9", "\U0001f600"]


def test_iter_stories_splits_on_delimiter(tmp_path):
    path = tmp_path / "raw.txt"
    path.write_text(
        "\nFirst story.\nLine two.\n<|endoftext|>\nSecond.\n<|endoftext|>\n\n"
        "<|endoftext|>\nThird<|endoftext|>Fourth\n",
        encoding="utf-8",
        newline="\n",
    )
    stories = [s.strip() for s in iter_stories(path)]
    assert stories == ["First story.\nLine two.", "Second.", "Third", "Fourth"]
