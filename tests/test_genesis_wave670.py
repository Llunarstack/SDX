"""Genesis wave 670: clamp_range."""

from __future__ import annotations

from utils.world.clamp_range import clamp_range


def test_clamp_range():
    assert clamp_range(5, 0, 3) == 3.0
