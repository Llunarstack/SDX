"""Genesis wave 462: acosh."""

from __future__ import annotations

from utils.world.acosh import acosh


def test_acosh():
    assert abs(acosh(1.0)) < 1e-12
