"""Genesis wave 373: percentile."""

from __future__ import annotations

from utils.world.percentile import percentile


def test_percentile():
    assert abs(percentile([1, 2, 3, 4], 50) - 2.5) < 1e-9
    assert abs(percentile([1, 2, 3, 4], 0) - 1) < 1e-9
    assert abs(percentile([1, 2, 3, 4], 100) - 4) < 1e-9
