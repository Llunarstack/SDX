"""Genesis wave 280: coalesce."""

from __future__ import annotations

from utils.world.coalesce import coalesce


def test_coalesce():
    assert coalesce(None, None, 3, 4) == 3
    assert coalesce(None, default=7) == 7
