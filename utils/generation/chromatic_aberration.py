"""Simple RGB channel shift chromatic aberration."""

from __future__ import annotations

from PIL import Image


def chromatic_aberration(image: Image.Image, *, offset: int = 2) -> Image.Image:
    img = image.convert("RGB")
    r, g, b = img.split()
    o = int(offset)
    r = r.transform(img.size, Image.Transform.AFFINE, (1, 0, -o, 0, 1, 0))
    b = b.transform(img.size, Image.Transform.AFFINE, (1, 0, o, 0, 1, 0))
    return Image.merge("RGB", (r, g, b))
