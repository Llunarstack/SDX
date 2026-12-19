"""Genesis wave 662: gcd."""

from __future__ import annotations

from utils.world.gcd import gcd


def test_gcd():
    assert gcd(12, 8) == 4
