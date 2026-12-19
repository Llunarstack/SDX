"""Genesis wave 738: step01."""

from __future__ import annotations

from utils.world.step01 import step01


def test_step01():
    assert step01(0.5, 0.4) == 0.0
    assert step01(0.5, 0.5) == 1.0
