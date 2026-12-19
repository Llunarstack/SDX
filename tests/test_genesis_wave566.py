"""Genesis wave 566: midpoint."""

from __future__ import annotations

from utils.world.midpoint import midpoint


def test_midpoint():
    assert abs(midpoint(0, 10) - 5.0) < 1e-9
