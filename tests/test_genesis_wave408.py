"""Genesis wave 408: fma."""

from __future__ import annotations

from utils.world.fma import fma


def test_fma():
    assert abs(fma(2, 3, 4) - 10) < 1e-9
