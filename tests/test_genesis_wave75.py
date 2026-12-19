"""Genesis wave 75: contrast stretch, slug."""

from __future__ import annotations

from PIL import Image
from utils.generation.contrast_stretch import contrast_stretch
from utils.world.slug import slugify


def test_stretch_slug():
    img = Image.new("RGB", (16, 16), (30, 30, 30))
    img.paste((220, 220, 220), (4, 4, 12, 12))
    assert contrast_stretch(img).size == img.size
    assert slugify("Hello, Genesis!!") == "hello-genesis"
    assert slugify("@@@") == "untitled"
