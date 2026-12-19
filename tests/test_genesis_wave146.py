"""Genesis wave 146: matte crop."""

from __future__ import annotations

from PIL import Image, ImageDraw
from utils.generation.matte_crop import matte_bbox, matte_crop


def test_matte_crop_rgb():
    img = Image.new("RGB", (40, 40), (0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rectangle([10, 12, 29, 27], fill=(200, 10, 10))
    box = matte_bbox(img, fill=(0, 0, 0))
    assert box == (10, 12, 30, 28)
    cropped = matte_crop(img)
    assert cropped.size == (20, 16)
