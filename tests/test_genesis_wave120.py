"""Genesis wave 120: flatten dict."""

from __future__ import annotations

from utils.world.flatten_dict import flatten_dict


def test_flatten():
    assert flatten_dict({"a": 1, "b": {"c": 2}}) == {"a": 1, "b.c": 2}
