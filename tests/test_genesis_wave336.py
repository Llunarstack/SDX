"""Genesis wave 336: wrap01."""

from __future__ import annotations

from utils.world.wrap01 import wrap01


def test_wrap01():
    assert abs(wrap01(1.25) - 0.25) < 1e-9
    assert abs(wrap01(-0.25) - 0.75) < 1e-9
