"""Genesis wave 129: coalesce."""

from __future__ import annotations

from utils.world.coalesce import coalesce


def test_coalesce():
    assert coalesce(None, "", "x", "y") == "x"
    assert coalesce(None, None, default="d") == "d"
