"""Genesis wave 537: min_frame."""

from __future__ import annotations

from PIL import Image
from pipelines.video.min_frame import min_frame


def test_min_frame():
    a = Image.new("RGB", (2, 2), (10, 50, 100))
    b = Image.new("RGB", (2, 2), (20, 5, 80))
    out = min_frame([a, b])
    assert out.getpixel((0, 0)) == (10, 5, 80)
