"""Genesis wave 82: strip metadata."""

from __future__ import annotations

from PIL import Image
from utils.generation.strip_metadata import strip_metadata


def test_strip():
    img = Image.new("RGB", (8, 8), (1, 2, 3))
    img.info["comment"] = "secret"
    out = strip_metadata(img)
    assert out.size == img.size
    assert "comment" not in out.info
