"""Genesis wave 365: stdev."""

from __future__ import annotations

from utils.world.stdev import stdev


def test_stdev():
    assert abs(stdev([1, 2, 3, 4]) - 1.1180339887) < 1e-6
