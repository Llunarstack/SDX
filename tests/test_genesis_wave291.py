"""Genesis wave 291: lerp."""

from __future__ import annotations

from utils.world.lerp import lerp


def test_lerp():
    assert abs(lerp(0, 10, 0.5) - 5.0) < 1e-9
    assert lerp(2, 4, 0) == 2
    assert lerp(2, 4, 1) == 4
