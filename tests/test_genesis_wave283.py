"""Genesis wave 283: window frames."""

from __future__ import annotations

from pipelines.video.window_frames import window_frames


def test_window_frames():
    assert window_frames([1, 2, 3, 4, 5], start=1, length=3) == [2, 3, 4]
    assert window_frames([1, 2, 3], start=2) == [3]
