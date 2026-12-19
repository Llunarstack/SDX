"""Thumbnail helper that never upscales."""

from __future__ import annotations

from PIL import Image


def make_thumbnail(image: Image.Image, *, max_side: int = 256) -> Image.Image:
    img = image.convert("RGB")
    w, h = img.size
    if max(w, h) <= max_side:
        return img.copy()
    img = img.copy()
    img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return img
