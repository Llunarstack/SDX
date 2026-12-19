"""Genesis wave 84: letterbox crop."""

from __future__ import annotations

from PIL import Image
from utils.generation.letter_box_crop import crop_letterbox, detect_letterbox


def test_letterbox():
    img = Image.new("RGB", (40, 30), (0, 0, 0))
    img.paste((120, 120, 120), (0, 5, 40, 25))
    box = detect_letterbox(img, thresh=10)
    assert box[1] >= 4 and box[3] <= 26
    cropped = crop_letterbox(img, thresh=10)
    assert cropped.size[1] < img.size[1]
