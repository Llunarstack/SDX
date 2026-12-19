"""Genesis wave 277: ensure_list."""

from __future__ import annotations

from utils.world.ensure_list import ensure_list


def test_ensure_list():
    assert ensure_list(None) == []
    assert ensure_list(1) == [1]
    assert ensure_list((1, 2)) == [1, 2]
