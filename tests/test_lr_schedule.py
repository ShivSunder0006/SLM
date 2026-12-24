"""P4-AC4: LR endpoints and monotonicity (pure Python, no torch)."""

from __future__ import annotations

import math

import pytest

from edgelm.training.lr_schedule import lr_at

PEAK, MIN, WARM, TOTAL = 6e-4, 6e-5, 200, 10_000


def lr(step: int) -> float:
    return lr_at(step, WARM, TOTAL, PEAK, MIN)


def test_warmup_endpoints():
    assert lr(0) == pytest.approx(PEAK / WARM, rel=1e-12)
    assert lr(WARM) == pytest.approx(PEAK, rel=1e-12)
    assert lr(WARM - 1) == pytest.approx(PEAK, rel=1e-12)  # (step + 1) / warmup
    # linear in between
    assert lr(WARM // 2 - 1) == pytest.approx(PEAK / 2, rel=1e-12)


def test_cosine_midpoint():
    mid = WARM + (TOTAL - WARM) // 2
    assert lr(mid) == pytest.approx((PEAK + MIN) / 2, rel=1e-9)


def test_end_equals_lr_min():
    assert lr(TOTAL) == MIN
    assert lr(TOTAL + 1234) == MIN
    assert lr(TOTAL - 1) == pytest.approx(MIN, rel=1e-3)
    assert lr(TOTAL - 1) > MIN


def test_monotone_after_warmup():
    warm = [lr(s) for s in range(WARM + 1)]
    assert all(b > a for a, b in zip(warm[:-2], warm[1:-1], strict=True))
    decay = [lr(s) for s in range(WARM, TOTAL + 50)]
    assert all(b <= a for a, b in zip(decay[:-1], decay[1:], strict=True))
    assert all(0 < v <= PEAK for v in warm) and all(MIN <= v <= PEAK for v in decay)


def test_zero_warmup_starts_at_peak():
    assert lr_at(0, 0, 100, 1e-3, 1e-4) == pytest.approx(1e-3)
    assert lr_at(50, 0, 100, 1e-3, 1e-4) == pytest.approx(0.5 * (1e-3 + 1e-4))


def test_formula_matches_closed_form():
    s = 3000
    progress = (s - WARM) / (TOTAL - WARM)
    expected = MIN + 0.5 * (PEAK - MIN) * (1 + math.cos(math.pi * progress))
    assert lr(s) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    "args",
    [(-1, 10, 100, 1e-3, 1e-4), (0, 10, 100, 1e-4, 1e-3), (0, -1, 100, 1e-3, 1e-4)],
)
def test_bad_arguments_raise(args):
    with pytest.raises(ValueError):
        lr_at(*args)
