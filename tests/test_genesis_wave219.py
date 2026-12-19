"""Genesis wave 219: frame repeat."""

from __future__ import annotations

from pipelines.video.frame_repeat import repeat_frames


def test_repeat_frames():
    assert repeat_frames([1, 2], times=3) == [1, 1, 1, 2, 2, 2]
