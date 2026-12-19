"""Genesis wave 454: crossfade_frames."""

from __future__ import annotations

from PIL import Image
from pipelines.video.crossfade_frames import crossfade_frames


def test_crossfade_frames():
    a = Image.new("RGB", (8, 8), (0, 0, 0))
    b = Image.new("RGB", (8, 8), (255, 255, 255))
    frames = crossfade_frames(a, b, steps=5)
    assert len(frames) == 5
    assert frames[0].getpixel((0, 0))[0] < frames[-1].getpixel((0, 0))[0]
