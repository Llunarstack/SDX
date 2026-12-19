"""Genesis wave 708: frame_at_time."""

from __future__ import annotations

from pipelines.video.frame_at_time import frame_at_time


def test_frame_at_time():
    frames = list(range(48))
    assert frame_at_time(frames, 1.0, fps=24.0) == 24
