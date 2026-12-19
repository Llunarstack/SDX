"""Genesis wave 565: opacity_ramp."""

from __future__ import annotations

from PIL import Image
from pipelines.video.opacity_ramp import opacity_ramp


def test_opacity_ramp():
    frame = Image.new("RGB", (8, 8), (255, 255, 255))
    frames = opacity_ramp(frame, steps=4)
    assert frames[0].getpixel((0, 0))[0] < frames[-1].getpixel((0, 0))[0]
