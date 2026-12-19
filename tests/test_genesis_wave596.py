"""Genesis wave 596: reciprocal."""

from __future__ import annotations

from utils.world.reciprocal import reciprocal


def test_reciprocal():
    assert abs(reciprocal(5) - 0.2) < 1e-12
