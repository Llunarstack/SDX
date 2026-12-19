"""Genesis wave 433: exp2."""

from __future__ import annotations

from utils.world.exp2 import exp2


def test_exp2():
    assert abs(exp2(3) - 8.0) < 1e-9
