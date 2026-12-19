"""Genesis wave 455: asinh."""

from __future__ import annotations

from utils.world.asinh import asinh


def test_asinh():
    assert abs(asinh(0.0)) < 1e-12
