"""Genesis wave 582: clamp01f."""

from __future__ import annotations

from utils.world.clamp01f import clamp01f


def test_clamp01f():
    assert clamp01f(-1) == 0.0
    assert clamp01f(2) == 1.0
    assert clamp01f(0.3) == 0.3
