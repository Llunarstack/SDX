"""Genesis wave 533: min_max_norm."""

from __future__ import annotations

from utils.world.min_max_norm import min_max_norm


def test_min_max_norm():
    assert abs(min_max_norm(5, 0, 10) - 0.5) < 1e-9
