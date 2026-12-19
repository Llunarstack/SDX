"""Genesis wave 124: sorted unique."""

from __future__ import annotations

from utils.world.sorted_unique import sorted_unique


def test_sorted_unique():
    assert sorted_unique(["b", "a", "b"]) == ["a", "b"]
