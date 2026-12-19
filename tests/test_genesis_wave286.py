"""Genesis wave 286: clamp."""

from __future__ import annotations

from utils.world.clamp import clamp


def test_clamp():
    assert clamp(5, 0, 10) == 5
    assert clamp(-1, 0, 10) == 0
    assert clamp(99, 0, 10) == 10
