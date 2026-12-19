"""Genesis wave 300: inverse_lerp."""

from __future__ import annotations

from utils.world.inverse_lerp import inverse_lerp


def test_inverse_lerp():
    assert abs(inverse_lerp(0, 10, 5) - 0.5) < 1e-9
    assert abs(inverse_lerp(2, 4, 2) - 0.0) < 1e-9
