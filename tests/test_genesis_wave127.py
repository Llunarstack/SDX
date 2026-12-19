"""Genesis wave 127: merge lists."""

from __future__ import annotations

from utils.world.merge_lists import merge_lists


def test_merge_lists():
    assert merge_lists(["a", "b"], ["b", "c"]) == ["a", "b", "c"]
    assert merge_lists(["a"], ["a"], unique=False) == ["a", "a"]
