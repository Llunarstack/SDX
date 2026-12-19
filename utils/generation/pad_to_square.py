"""Pad image to square canvas."""

from __future__ import annotations

from PIL import Image


def pad_to_square(image: Image.Image, *, color: tuple[int, int, int] = (0, 0, 0)) -> Image.Image:
    img = image.convert("RGB")
    w, h = img.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), color)
    canvas.paste(img, ((side - w) // 2, (side - h) // 2))
    return canvas
