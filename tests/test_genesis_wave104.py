"""Genesis wave 104: once guard."""

from __future__ import annotations

from utils.world.once import clear_once, once


def test_once():
    clear_once()
    n = {"c": 0}

    def inc():
        n["c"] += 1
        return n["c"]

    assert once(("x",), inc) == 1
    assert once(("x",), inc) is None
    assert once(("y",), inc) == 2
