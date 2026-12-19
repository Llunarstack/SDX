"""Genesis wave 466: atanh."""

from __future__ import annotations

from utils.world.atanh import atanh


def test_atanh():
    assert abs(atanh(0.0)) < 1e-12
