"""Genesis wave 388: clamp01."""

from __future__ import annotations

from utils.world.clamp01 import clamp01


def test_clamp01():
    assert clamp01(1.5) == 1.0 and clamp01(-0.2) == 0.0
