"""Genesis wave 792: prefix_tokens / copy_image."""

from __future__ import annotations

from PIL import Image
from utils.generation.copy_image import copy_image
from utils.prompt.prefix_tokens import prefix_tokens


def test_wave792():
    assert prefix_tokens(["cat", "dog"], "cute ") == ["cute cat", "cute dog"]
    img = Image.new("RGB", (2, 2), (1, 2, 3))
    out = copy_image(img)
    assert out is not img and out.size == img.size
