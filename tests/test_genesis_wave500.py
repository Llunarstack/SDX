"""Genesis wave 500: hypot3."""

from __future__ import annotations

from utils.world.hypot3 import hypot3


def test_hypot3():
    assert abs(hypot3(3, 4, 12) - 13.0) < 1e-9
