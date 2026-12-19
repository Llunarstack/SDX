"""Genesis wave 634: loop_pingpong."""

from __future__ import annotations

from pipelines.video.loop_pingpong import loop_pingpong


def test_loop_pingpong():
    out = loop_pingpong([1, 2, 3], times=2)
    assert out == [1, 2, 3, 2, 1, 2, 3, 2]
