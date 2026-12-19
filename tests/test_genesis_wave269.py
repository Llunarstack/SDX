"""Genesis wave 269: pick keys."""

from __future__ import annotations

from utils.world.pick import pick


def test_pick():
    assert pick({"a": 1, "b": 2, "c": 3}, ["c", "a", "z"]) == {"c": 3, "a": 1}
