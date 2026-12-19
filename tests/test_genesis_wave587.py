"""Genesis wave 587: sq."""

from __future__ import annotations

from utils.world.sq import sq


def test_sq():
    assert abs(sq(4) - 16.0) < 1e-12
