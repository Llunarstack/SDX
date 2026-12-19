"""Genesis wave 382: range_."""

from __future__ import annotations

from utils.world.range_ import range_


def test_range_():
    assert abs(range_([1, 5, 3]) - 4) < 1e-9
