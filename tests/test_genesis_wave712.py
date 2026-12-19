"""Genesis wave 712: duration_frames."""

from __future__ import annotations

from pipelines.video.duration_frames import duration_frames


def test_duration_frames():
    assert abs(duration_frames(list(range(48)), fps=24) - 2.0) < 1e-9
