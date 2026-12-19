"""Genesis wave 714: safe_thumbnail."""

from __future__ import annotations

from PIL import Image
from utils.generation.safe_thumbnail import safe_thumbnail


def test_safe_thumbnail():
    img = Image.new("RGB", (200, 100), (0, 0, 0))
    out = safe_thumbnail(img, (50, 50))
    assert out.size[0] <= 50 and out.size[1] <= 50
