"""Genesis wave 358: sum_."""

from __future__ import annotations

from utils.world.sum_ import sum_


def test_sum_():
    assert abs(sum_([1, 2, 3]) - 6) < 1e-9
