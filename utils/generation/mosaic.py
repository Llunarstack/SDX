"""Block mosaic / pixelate."""

from __future__ import annotations

from PIL import Image


def mosaic(image: Image.Image, *, block: int = 8) -> Image.Image:
    block = max(1, int(block))
    img = image.convert("RGB")
    w, h = img.size
    small = img.resize((max(1, w // block), max(1, h // block)), Image.Resampling.NEAREST)
    return small.resize((w, h), Image.Resampling.NEAREST)
