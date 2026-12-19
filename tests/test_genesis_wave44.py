"""Genesis wave 44: pixel sort, ascii preview."""

from __future__ import annotations

from PIL import Image
from utils.generation.ascii_preview import to_ascii
from utils.generation.pixel_sort import pixel_sort


def test_pixel_sort_ascii():
    img = Image.new("RGB", (32, 16), (30, 30, 30))
    img.paste((220, 220, 220), (4, 4, 28, 12))
    sorted_img = pixel_sort(img, threshold=0.3)
    assert sorted_img.size == img.size
    text = to_ascii(img, width=20)
    assert len(text.splitlines()) >= 1
    assert any(ch in text for ch in "#%*+")
