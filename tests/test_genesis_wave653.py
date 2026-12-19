"""Genesis wave 653: popcount."""

from __future__ import annotations

from utils.world.popcount import popcount


def test_popcount():
    assert popcount(7) == 3
