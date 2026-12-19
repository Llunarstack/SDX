"""Genesis wave 753: reduce_frames."""

from __future__ import annotations

from pipelines.video.reduce_frames import reduce_frames


def test_reduce_frames():
    assert reduce_frames([1, 2, 3, 4], lambda a, b: a + b) == 10
