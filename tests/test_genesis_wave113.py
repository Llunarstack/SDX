"""Genesis wave 113: draw text box."""

from __future__ import annotations

from PIL import Image
from utils.generation.draw_text_box import draw_text_box


def test_draw_text_box():
    img = Image.new("RGB", (80, 40), (40, 40, 40))
    out = draw_text_box(img, "genesis")
    assert out.size == img.size
