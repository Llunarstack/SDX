"""Genesis wave 200: image diff heatmap."""

from __future__ import annotations

from PIL import Image
from utils.generation.image_diff_heatmap import diff_heatmap


def test_diff_heatmap():
    a = Image.new("RGB", (16, 16), (0, 0, 0))
    b = Image.new("RGB", (16, 16), (255, 0, 0))
    heat = diff_heatmap(a, b, amplify=3.0)
    assert heat.size == (16, 16)
    assert heat.getpixel((0, 0))[0] == 255
