"""Genesis wave 400: fabs."""

from __future__ import annotations

from utils.world.fabs import fabs


def test_fabs():
    assert fabs(-3.5) == 3.5
