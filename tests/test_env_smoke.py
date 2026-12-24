"""Package import smoke tests."""

from __future__ import annotations

import importlib

import pytest

SUBPACKAGES = (
    "data",
    "tokenizer",
    "model",
    "training",
    "evaluation",
    "inference",
    "export",
    "utils",
)


def test_package_imports():
    edgelm = importlib.import_module("edgelm")
    assert edgelm.__version__
    for name in SUBPACKAGES:
        importlib.import_module(f"edgelm.{name}")
    importlib.import_module("edgelm.utils.config")
    importlib.import_module("edgelm.utils.seed")


def test_seed_everything_reproducible():
    torch = pytest.importorskip("torch")
    import random

    import numpy as np

    from edgelm.utils.seed import seed_everything

    def draw():
        return random.random(), float(np.random.rand()), float(torch.rand(1))

    seed_everything(1234)
    a = draw()
    seed_everything(1234)
    b = draw()
    seed_everything(1234, rank=1)
    c = draw()
    assert a == b
    assert a != c
