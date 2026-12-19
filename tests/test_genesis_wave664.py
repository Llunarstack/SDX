"""Genesis wave 664: lcm."""

from __future__ import annotations

from utils.world.lcm import lcm


def test_lcm():
    assert lcm(4, 6) == 12
