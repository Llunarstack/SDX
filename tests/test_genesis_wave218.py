"""Genesis wave 218: bounded dict."""

from __future__ import annotations

from utils.world.bounded_dict import BoundedDict


def test_bounded_dict():
    d: BoundedDict[str, int] = BoundedDict(maxsize=2)
    d["a"] = 1
    d["b"] = 2
    d["c"] = 3
    assert "a" not in d and d["b"] == 2 and d["c"] == 3
