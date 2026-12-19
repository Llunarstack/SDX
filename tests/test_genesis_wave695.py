"""Genesis wave 695: in_range."""

from __future__ import annotations

from utils.world.in_range import in_range


def test_in_range():
    assert in_range(5, 0, 10) is True
    assert in_range(11, 0, 10) is False
