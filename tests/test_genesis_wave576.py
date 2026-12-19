"""Genesis wave 576: duotone_map."""

from __future__ import annotations

from PIL import Image
from utils.generation.duotone_map import duotone_map


def test_duotone_map():
    img = Image.new("RGB", (4, 4), (128, 128, 128))
    out = duotone_map(img)
    assert out.size == img.size
