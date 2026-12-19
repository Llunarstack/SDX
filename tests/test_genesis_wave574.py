"""Genesis wave 574: inverse."""

from __future__ import annotations

from utils.world.inverse import inverse


def test_inverse():
    assert abs(inverse(4) - 0.25) < 1e-12
    assert inverse(0, default=-1) == -1.0
