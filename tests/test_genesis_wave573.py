"""Genesis wave 573: pan_frames."""

from __future__ import annotations

from PIL import Image
from pipelines.video.pan_frames import pan_frames


def test_pan_frames():
    img = Image.new("RGB", (40, 10), (0, 0, 0))
    frames = pan_frames(img, view_width=20, steps=5)
    assert len(frames) == 5
    assert frames[0].size == (20, 10)
