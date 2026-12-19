"""Genesis wave 726: fract01."""

from __future__ import annotations

from utils.world.fract01 import fract01


def test_fract01():
    assert abs(fract01(2.25) - 0.25) < 1e-12
