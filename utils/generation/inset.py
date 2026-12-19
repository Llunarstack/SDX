"""Inset crop by N pixels on each side."""

from __future__ import annotations

from PIL import Image


def inset(image: Image.Image, *, px: int = 4) -> Image.Image:
    img = image.convert("RGB")
    p = max(0, int(px))
    w, h = img.size
    if 2 * p >= w or 2 * p >= h:
        return img.copy()
    return img.crop((p, p, w - p, h - p))
