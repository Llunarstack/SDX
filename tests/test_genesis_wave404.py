"""Genesis wave 404: fmin."""

from __future__ import annotations

from utils.world.fmin import fmin


def test_fmin():
    assert fmin(1.0, 2.0) == 1.0
    assert fmin(float("nan"), 3.0) == 3.0
