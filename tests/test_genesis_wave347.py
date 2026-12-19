"""Genesis wave 347: minmax."""

from __future__ import annotations

from utils.world.minmax import minmax


def test_minmax():
    assert minmax([3, -1, 7, 2]) == (-1.0, 7.0)
