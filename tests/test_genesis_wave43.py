"""Genesis wave 43: anaglyph + capabilities CLI smoke."""

from __future__ import annotations

from PIL import Image
from scripts.tools import genesis as genesis_cli
from utils.generation.anaglyph import anaglyph


def test_anaglyph_and_capabilities_cli():
    img = Image.new("RGB", (40, 20), (100, 150, 200))
    out = anaglyph(img, disparity=3)
    assert out.size == img.size
    assert genesis_cli.main(["capabilities"]) == 0
