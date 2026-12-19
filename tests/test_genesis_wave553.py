"""Genesis wave 553: std_frame."""

from __future__ import annotations

from PIL import Image
from pipelines.video.std_frame import std_frame


def test_std_frame():
    a = Image.new("RGB", (4, 4), (0, 0, 0))
    b = Image.new("RGB", (4, 4), (255, 255, 255))
    out = std_frame([a, b])
    assert out.size == (4, 4)
    assert out.getpixel((0, 0))[0] > 0
