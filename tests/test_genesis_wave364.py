"""Genesis wave 364: variance."""

from __future__ import annotations

from utils.world.variance import variance


def test_variance():
    assert abs(variance([1, 2, 3, 4]) - 1.25) < 1e-9
