"""Genesis wave 507: clamp_int."""

from __future__ import annotations

from utils.world.clamp_int import clamp_int


def test_clamp_int():
    assert clamp_int(5, 0, 10) == 5
    assert clamp_int(-1, 0, 10) == 0
    assert clamp_int(99, 0, 10) == 10
