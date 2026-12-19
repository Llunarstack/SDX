"""Genesis wave 680: length_frames."""

from __future__ import annotations

from pipelines.video.length_frames import length_frames


def test_length_frames():
    assert length_frames([1, 2, 3]) == 3
