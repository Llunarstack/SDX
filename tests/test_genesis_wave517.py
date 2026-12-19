"""Genesis wave 517: wipe_frames."""

from __future__ import annotations

from PIL import Image
from pipelines.video.wipe_frames import wipe_frames


def test_wipe_frames():
    a = Image.new("RGB", (16, 8), (0, 0, 0))
    b = Image.new("RGB", (16, 8), (255, 255, 255))
    frames = wipe_frames(a, b, steps=4)
    assert len(frames) == 4
