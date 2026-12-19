"""Genesis wave 122: take."""

from __future__ import annotations

from utils.world.take import take


def test_take():
    assert take(range(10), 3) == [0, 1, 2]
    assert take(range(2), 5) == [0, 1]
