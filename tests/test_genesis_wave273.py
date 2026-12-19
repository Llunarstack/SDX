"""Genesis wave 273: omit keys."""

from __future__ import annotations

from utils.world.omit import omit


def test_omit():
    assert omit({"a": 1, "b": 2, "c": 3}, ["b"]) == {"a": 1, "c": 3}
