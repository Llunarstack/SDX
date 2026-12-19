"""Genesis wave 643: shadows_highlights."""

from __future__ import annotations

from PIL import Image
from utils.generation.shadows_highlights import shadows_highlights


def test_shadows_highlights():
    img = Image.new("RGB", (8, 8), (40, 40, 40))
    out = shadows_highlights(img, shadows=0.3, highlights=0.0)
    assert out.getpixel((0, 0))[0] > 40
