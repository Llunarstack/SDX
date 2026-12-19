"""Add a polaroid-style white border and slight rotation."""

from __future__ import annotations

from PIL import Image, ImageOps


def polaroid(image: Image.Image, *, border: int = 24, bottom_extra: int = 36) -> Image.Image:
    img = image.convert("RGB")
    b = max(0, int(border))
    extra = max(0, int(bottom_extra))
    framed = ImageOps.expand(img, border=b, fill=(250, 250, 245))
    if extra:
        w, h = framed.size
        canvas = Image.new("RGB", (w, h + extra), (250, 250, 245))
        canvas.paste(framed, (0, 0))
        framed = canvas
    return framed
