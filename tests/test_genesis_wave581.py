"""Genesis wave 581: ken_burns."""

from __future__ import annotations

from PIL import Image
from pipelines.video.ken_burns import ken_burns


def test_ken_burns():
    img = Image.new("RGB", (64, 48), (30, 40, 50))
    frames = ken_burns(img, steps=4, end_scale=1.3)
    assert len(frames) == 4
    assert frames[0].size == img.size
