"""Genesis wave 38: unsharp, local contrast."""

from __future__ import annotations

from PIL import Image
from utils.generation.local_contrast import local_contrast
from utils.generation.unsharp import unsharp_mask


def test_unsharp_local():
    img = Image.new("RGB", (32, 32), (80, 80, 80))
    img.paste((200, 200, 200), (8, 8, 24, 24))
    assert unsharp_mask(img, amount=0.8).size == img.size
    assert local_contrast(img).size == img.size
