"""Genesis wave 439: sinh."""

from __future__ import annotations

from utils.world.sinh import sinh


def test_sinh():
    assert abs(sinh(0.0)) < 1e-12
