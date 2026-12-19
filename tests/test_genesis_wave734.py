"""Genesis wave 734: map_frames / filter_frames."""

from __future__ import annotations

from pipelines.video.filter_frames import filter_frames
from pipelines.video.map_frames import map_frames


def test_map_filter_frames():
    assert map_frames([1, 2, 3], lambda x: x * 2) == [2, 4, 6]
    assert filter_frames([1, 2, 3, 4], lambda x: x % 2 == 0) == [2, 4]
