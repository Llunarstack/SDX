"""Genesis wave 263: deep_merge."""

from __future__ import annotations

from utils.world.deep_merge import deep_merge


def test_deep_merge():
    assert deep_merge({"a": 1, "b": {"c": 2}}, {"b": {"d": 3}, "e": 4}) == {
        "a": 1,
        "b": {"c": 2, "d": 3},
        "e": 4,
    }
