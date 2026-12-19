"""Genesis wave 498: fade_in_frames."""

from __future__ import annotations

from PIL import Image
from pipelines.video.fade_in_frames import fade_in_frames


def test_fade_in_frames():
    frame = Image.new("RGB", (8, 8), (255, 255, 255))
    frames = fade_in_frames(frame, steps=4)
    assert len(frames) == 4
    assert frames[0].getpixel((0, 0))[0] < frames[-1].getpixel((0, 0))[0]
