"""Genesis wave 333: hypot."""

from __future__ import annotations

from utils.world.hypot import hypot


def test_hypot():
    assert abs(hypot(3, 4) - 5) < 1e-9
