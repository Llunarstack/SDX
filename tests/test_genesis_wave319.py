"""Genesis wave 319: fract."""

from __future__ import annotations

from utils.world.fract import fract


def test_fract():
    assert abs(fract(3.25) - 0.25) < 1e-9
    assert abs(fract(-1.25) + 0.25) < 1e-9
