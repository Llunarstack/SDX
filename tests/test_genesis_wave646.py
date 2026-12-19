"""Genesis wave 646: trailing_zeros."""

from __future__ import annotations

from utils.world.trailing_zeros import trailing_zeros


def test_trailing_zeros():
    assert trailing_zeros(8) == 3
    assert trailing_zeros(7) == 0
