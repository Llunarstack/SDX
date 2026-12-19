"""Genesis wave 114: dedupe."""

from __future__ import annotations

from utils.world.dedupe import dedupe


def test_dedupe():
    assert dedupe(["a", "b", "a", "c"]) == ["a", "b", "c"]
