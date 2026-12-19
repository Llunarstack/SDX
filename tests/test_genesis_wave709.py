"""Genesis wave 709: inverse_lerp_clamped."""

from __future__ import annotations

from utils.world.inverse_lerp_clamped import inverse_lerp_clamped


def test_inverse_lerp_clamped():
    assert abs(inverse_lerp_clamped(0, 10, 5) - 0.5) < 1e-12
    assert inverse_lerp_clamped(0, 10, 50) == 1.0
