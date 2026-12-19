"""Genesis wave 339: isfinite."""

from __future__ import annotations

from utils.world.isfinite import isfinite


def test_isfinite():
    assert isfinite(1.0)
    assert not isfinite(float("inf"))
    assert not isfinite(float("nan"))
