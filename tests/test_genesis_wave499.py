"""Genesis wave 499: fade_out_frames."""

from __future__ import annotations

from PIL import Image
from pipelines.video.fade_out_frames import fade_out_frames


def test_fade_out_frames():
    frame = Image.new("RGB", (8, 8), (255, 255, 255))
    frames = fade_out_frames(frame, steps=4)
    assert frames[0].getpixel((0, 0))[0] > frames[-1].getpixel((0, 0))[0]
