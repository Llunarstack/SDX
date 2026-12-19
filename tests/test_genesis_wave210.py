"""Genesis wave 210: color quantize."""

from __future__ import annotations

from PIL import Image, ImageDraw
from utils.generation.quantize_colors import quantize_colors


def test_quantize_colors():
    img = Image.new("RGB", (32, 32), (0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, 15, 31], fill=(255, 0, 0))
    draw.rectangle([16, 0, 31, 31], fill=(0, 255, 0))
    out = quantize_colors(img, colors=4)
    assert out.size == img.size and out.mode == "RGB"
