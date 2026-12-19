"""Genesis wave 403: fmax."""

from __future__ import annotations

from utils.world.fmax import fmax


def test_fmax():
    assert fmax(1.0, 2.0) == 2.0
    assert fmax(float("nan"), 3.0) == 3.0
