"""Genesis wave 244: dedupe list."""

from __future__ import annotations

from utils.world.dedupe_list import dedupe


def test_dedupe():
    assert dedupe(["a", "b", "a", "c", "b"]) == ["a", "b", "c"]
