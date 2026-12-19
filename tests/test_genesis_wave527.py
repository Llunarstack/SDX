"""Genesis wave 527: polaroid."""

from __future__ import annotations

from PIL import Image
from utils.generation.polaroid import polaroid


def test_polaroid():
    img = Image.new("RGB", (40, 40), (10, 20, 30))
    out = polaroid(img, border=8, bottom_extra=12)
    assert out.size[0] == 56
    assert out.size[1] == 68
