"""Genesis wave 525: avg_frame."""

from __future__ import annotations

from PIL import Image
from pipelines.video.avg_frame import avg_frame


def test_avg_frame():
    a = Image.new("RGB", (4, 4), (0, 0, 0))
    b = Image.new("RGB", (4, 4), (100, 100, 100))
    out = avg_frame([a, b])
    assert out.getpixel((0, 0)) == (50, 50, 50)
