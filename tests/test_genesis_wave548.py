"""Genesis wave 548: median_frame."""

from __future__ import annotations

from PIL import Image
from pipelines.video.median_frame import median_frame


def test_median_frame():
    frames = [
        Image.new("RGB", (2, 2), (0, 0, 0)),
        Image.new("RGB", (2, 2), (100, 100, 100)),
        Image.new("RGB", (2, 2), (200, 200, 200)),
    ]
    out = median_frame(frames)
    assert out.getpixel((0, 0)) == (100, 100, 100)
