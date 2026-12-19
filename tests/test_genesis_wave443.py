"""Genesis wave 443: chromatic_aberration."""

from __future__ import annotations

from PIL import Image
from utils.generation.chromatic_aberration import chromatic_aberration


def test_chromatic_aberration():
    img = Image.new("RGB", (20, 10), (128, 128, 128))
    out = chromatic_aberration(img, offset=2)
    assert out.size == img.size
