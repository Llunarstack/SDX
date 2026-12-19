"""Genesis wave 391: isnan."""

from __future__ import annotations

from utils.world.isnan import isnan


def test_isnan():
    assert isnan(float("nan"))
    assert not isnan(0.0)
