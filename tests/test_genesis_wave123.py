"""Genesis wave 123: is_blank."""

from __future__ import annotations

from PIL import Image
from utils.generation.is_blank import is_blank


def test_is_blank():
    assert is_blank(Image.new("RGB", (16, 16), (40, 40, 40)))
    img = Image.new("RGB", (16, 16), (40, 40, 40))
    img.paste((255, 255, 255), (0, 0, 8, 8))
    assert not is_blank(img, std_thresh=1.0)
