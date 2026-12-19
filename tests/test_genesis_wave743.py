"""Genesis wave 743: pulse01."""

from __future__ import annotations

from utils.world.pulse01 import pulse01


def test_pulse01():
    assert pulse01(0.5, 0.0, 1.0) == 1.0
    assert pulse01(2.0, 0.0, 1.0) == 0.0
