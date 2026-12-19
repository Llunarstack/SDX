"""Genesis wave 749: mix01."""

from __future__ import annotations

from utils.world.mix01 import mix01


def test_mix01():
    assert abs(mix01(0, 10, 0.5) - 5.0) < 1e-12
