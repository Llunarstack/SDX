"""Genesis wave 257: flatten_dict."""

from __future__ import annotations

from utils.world.flatten_dict import flatten_dict


def test_flatten_dict():
    assert flatten_dict({"a": {"b": 1}, "c": 2}) == {"a.b": 1, "c": 2}
