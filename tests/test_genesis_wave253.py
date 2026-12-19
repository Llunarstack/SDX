"""Genesis wave 253: take / take_last."""

from __future__ import annotations

from utils.world.take import take, take_last


def test_take():
    assert take([1, 2, 3, 4], 2) == [1, 2]
    assert take_last([1, 2, 3, 4], 2) == [3, 4]
