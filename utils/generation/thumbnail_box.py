"""Compute thumbnail size that fits in a max box (no resize)."""

from __future__ import annotations

from PIL import Image


def thumbnail_box(image: Image.Image, max_size: tuple[int, int]) -> tuple[int, int]:
    img = image.convert("RGB")
    tw, th = max(1, int(max_size[0])), max(1, int(max_size[1]))
    w, h = img.size
    scale = min(tw / w, th / h, 1.0)
    return max(1, int(round(w * scale))), max(1, int(round(h * scale)))
