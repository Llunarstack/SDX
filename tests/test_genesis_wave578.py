"""Genesis wave 578: tilt_frames."""

from __future__ import annotations

from PIL import Image
from pipelines.video.tilt_frames import tilt_frames


def test_tilt_frames():
    img = Image.new("RGB", (10, 40), (0, 0, 0))
    frames = tilt_frames(img, view_height=20, steps=5)
    assert len(frames) == 5
    assert frames[0].size == (10, 20)
