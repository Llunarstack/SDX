"""Genesis wave 716: fps_from_duration."""

from __future__ import annotations

from pipelines.video.fps_from_duration import fps_from_duration


def test_fps_from_duration():
    assert abs(fps_from_duration(list(range(48)), 2.0) - 24.0) < 1e-9
