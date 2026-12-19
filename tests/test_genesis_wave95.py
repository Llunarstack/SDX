"""Genesis wave 95: border detect / auto trim."""

from __future__ import annotations

from PIL import Image
from utils.generation.border_detect import auto_trim, content_bbox


def test_auto_trim():
    img = Image.new("RGB", (40, 40), (255, 255, 255))
    img.paste((10, 20, 30), (8, 8, 30, 30))
    box = content_bbox(img, tol=5)
    assert box[0] <= 8 and box[2] >= 30
    trimmed = auto_trim(img, tol=5)
    assert trimmed.size[0] < 40
