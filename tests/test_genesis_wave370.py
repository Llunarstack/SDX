"""Genesis wave 370: median."""

from __future__ import annotations

from utils.world.median import median


def test_median():
    assert median([1, 3, 2]) == 2
    assert abs(median([1, 2, 3, 4]) - 2.5) < 1e-9
