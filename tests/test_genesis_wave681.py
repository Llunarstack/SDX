"""Genesis wave 681: avg2."""

from __future__ import annotations

from utils.world.avg2 import avg2


def test_avg2():
    assert abs(avg2(2, 6) - 4.0) < 1e-12
