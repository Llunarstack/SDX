"""Genesis wave 411: remainder."""

from __future__ import annotations

from utils.world.remainder import remainder


def test_remainder():
    assert abs(remainder(5.5, 2.0) - (-0.5)) < 1e-9 or abs(remainder(5.5, 2.0) - 1.5) < 1e-9
