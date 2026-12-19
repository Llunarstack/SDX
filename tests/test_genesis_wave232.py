"""Genesis wave 232: reverse frames."""

from __future__ import annotations

from pipelines.video.reverse_frames import reverse_frames


def test_reverse_frames():
    assert reverse_frames([1, 2, 3]) == [3, 2, 1]
