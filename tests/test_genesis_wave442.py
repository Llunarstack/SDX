"""Genesis wave 442: cosh."""

from __future__ import annotations

from utils.world.cosh import cosh


def test_cosh():
    assert abs(cosh(0.0) - 1.0) < 1e-12
