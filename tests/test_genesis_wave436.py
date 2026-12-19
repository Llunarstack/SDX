"""Genesis wave 436: unsharp_mask."""

from __future__ import annotations

from PIL import Image
from utils.generation.unsharp_mask import unsharp_mask


def test_unsharp_mask():
    img = Image.new("RGB", (16, 16), (128, 128, 128))
    img.putpixel((8, 8), (255, 255, 255))
    out = unsharp_mask(img, radius=1.0, amount=1.0)
    assert out.size == (16, 16)
