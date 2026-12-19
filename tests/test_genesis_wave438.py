"""Genesis wave 438: interleave_frames."""

from __future__ import annotations

from pipelines.video.interleave_frames import interleave_frames


def test_interleave_frames():
    assert interleave_frames([1, 3], [2, 4, 5]) == [1, 2, 3, 4, 5]
