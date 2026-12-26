"""Render README.md and MODEL_CARD.md from docs/templates and benchmarks/results (P11-AC1, AC2).

    python scripts/render_docs.py            # write README.md and MODEL_CARD.md
    python scripts/render_docs.py --check    # CI: fail if the committed files differ

Templates get numbers only through two helpers:

    m("eval_100m.test.doc.ppl", ".2f")   a measured value: <results file>.<dotted path>
    c("t4_tdp_w")                         a fixed constant from CONSTANTS below, with its source

A missing key is an error. So is a decimal, a percentage or a grouped number typed directly into a
template, and a placeholder left in the output. Every rendered value is listed with its key in a
"Number provenance" table at the end of each document.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import jinja2

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "benchmarks" / "results"
TEMPLATES = REPO / "docs" / "templates"
DOCS = {"README.md.j2": "README.md", "MODEL_CARD.md.j2": "MODEL_CARD.md"}
PLACEHOLDERS = ("[ESTIMATE]", "[TO MEASURE]", "{{", "}}")

# Fixed values that are not measurements: (value, where it is defined).
CONSTANTS = {
    "t4_tdp_w": (70, "NVIDIA T4 board power limit; `docs/decisions.md` ADR-006"),
    "n_gpus": (2, "Kaggle T4 x2; `docs/decisions.md` ADR-006"),
    "phone_name": ("Samsung Galaxy S24 FE", "`docs/android.md`"),
}


class RenderError(RuntimeError):
    pass


def lookup(key: str, results: Path = RESULTS):
    """Value at ``<file>.<dotted.path>``. File names and dict keys may contain dots themselves."""
    parts = key.split(".")
    for i in range(1, len(parts) + 1):
        path = results / (".".join(parts[:i]) + ".json")
        if path.is_file():
            return _walk(json.loads(path.read_text("utf-8")), parts[i:], key)
    raise RenderError(f"{key}: no results file matches this key")


def _walk(node, parts: list[str], key: str):
    if not parts:
        return node
    if isinstance(node, list):
        if not parts[0].isdigit() or int(parts[0]) >= len(node):
            raise RenderError(f"{key}: no list item {parts[0]!r}")
        return _walk(node[int(parts[0])], parts[1:], key)
    if isinstance(node, dict):
        for n in range(len(parts), 0, -1):  # longest first: "tokenizer.json" is one key
            head = ".".join(parts[:n])
            if head in node:
                return _walk(node[head], parts[n:], key)
    raise RenderError(f"{key}: missing key {parts[0]!r}")


def format_value(value, fmt: str | None) -> str:
    """``fmt`` is a format spec, optionally scaled: "pct:.1f" (x100, %), "mb:.1f", "bn:.2f"."""
    if value is None:
        raise RenderError("value is null")
    if not fmt:
        return str(value)
    scale, _, spec = fmt.rpartition(":") if ":" in fmt else ("", "", fmt)
    if scale == "pct":
        return format(100 * value, spec) + "%"
    div = {"": 1, "mb": 1e6, "bn": 1e9, "million": 1e6}.get(scale)
    if div is None:
        raise RenderError(f"unknown scale {scale!r}")
    return format(value / div if scale else value, spec)


class Recorder:
    """The template helpers. Remembers every value it hands out."""

    def __init__(self, results: Path = RESULTS):
        self.results = results
        self.rows: list[tuple[str, str]] = []

    def _add(self, text: str, source: str) -> str:
        if (text, source) not in self.rows:
            self.rows.append((text, source))
        return text

    def m(self, key: str, fmt: str | None = None) -> str:
        try:
            return self._add(format_value(lookup(key, self.results), fmt), f"`{key}`")
        except (RenderError, TypeError, ValueError) as e:
            raise RenderError(f"m({key!r}, {fmt!r}): {e}") from e

    def c(self, name: str) -> str:
        if name not in CONSTANTS:
            raise RenderError(f"c({name!r}): unknown constant")
        value, source = CONSTANTS[name]
        return self._add(str(value), source)

    def energy_kwh(self, hours_key: str, fmt: str = ".1f") -> str:
        """Upper bound: session hours x GPUs x board power."""
        kwh = (lookup(hours_key, self.results) * CONSTANTS["n_gpus"][0]
               * CONSTANTS["t4_tdp_w"][0] / 1000)  # fmt: skip
        return self._add(format(kwh, fmt), f"`{hours_key}` x 2 GPUs x 70 W / 1000")

    def keys(self, key: str) -> list[str]:
        return list(lookup(key, self.results))

    def table(self) -> str:
        head = "| Value | Source |\n|---|---|\n"
        return head + "\n".join(
            f"| {v if len(v) <= 80 else v[:60] + '…'} | {s} |".replace("\n", " ")
            for v, s in self.rows
        )


# A decimal, a percentage or a grouped number: in these documents, almost always a measurement.
_HAND_TYPED = re.compile(
    r"(?<![\w./-])\d+(?:\.\d+)+(?![\w-])|(?<![\w.])\d+(?:\.\d+)?\s?%|\d{1,3}(?:,\d{3})+"
)
_SKIP = re.compile(
    r"```.*?```|\{\{.*?\}\}|\{%.*?%\}|\{#.*?#\}|`[^`\n]*`|\]\([^)]*\)|\A---\n.*?\n---\n", re.S
)


def hand_typed_numbers(template: str) -> list[str]:
    """Numbers written into the template's own prose, outside code, links and helpers."""
    return [x.group(0) for x in _HAND_TYPED.finditer(_SKIP.sub(" ", template))]


def render(name: str, templates: Path = TEMPLATES, results: Path = RESULTS) -> str:
    source = (templates / name).read_text("utf-8")
    if typed := hand_typed_numbers(source):
        raise RenderError(f"{name}: numbers typed into the template, use m() or c(): {typed}")
    rec = Recorder(results)
    env = jinja2.Environment(undefined=jinja2.StrictUndefined, trim_blocks=True, lstrip_blocks=True,
                             keep_trailing_newline=True)  # fmt: skip
    env.globals.update(m=rec.m, c=rec.c, energy_kwh=rec.energy_kwh, keys=rec.keys)
    text = env.from_string(source).render().rstrip("\n")
    text += (
        "\n\n## Number provenance\n\n"
        "Rendered by `scripts/render_docs.py`; don't edit this file by hand. Each value comes from "
        "the listed key in `benchmarks/results/`, or from the listed fixed source.\n\n"
        f"<details>\n<summary>All rendered values</summary>\n\n{rec.table()}\n\n</details>\n"
    )
    if found := [p for p in PLACEHOLDERS if p in text]:
        raise RenderError(f"{name}: placeholders left in the output: {found}")
    return text


def main(argv=None, repo: Path = REPO) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--check", action="store_true", help="compare with the committed files")
    args = p.parse_args(argv)
    drift = []
    for template, out in DOCS.items():
        text = render(template, repo / "docs" / "templates", repo / "benchmarks" / "results")
        path = repo / out
        if not args.check:
            path.write_text(text, "utf-8", newline="\n")
            print(f"wrote {out}")
        elif not path.is_file() or path.read_text("utf-8") != text:
            drift.append(out)
    if drift:
        print(f"out of date: {', '.join(drift)}. Run: python scripts/render_docs.py")
        return 1
    if args.check:
        print("docs match the results")
    return 0


if __name__ == "__main__":
    sys.exit(main())
