"""Create a thumbnail that fits within max box."""

from __future__ import annotations

from PIL import Image


def safe_thumbnail(image: Image.Image, max_size: tuple[int, int]) -> Image.Image:
    img = image.convert("RGB")
    out = img.copy()
    out.thumbnail((max(1, int(max_size[0])), max(1, int(max_size[1]))), Image.Resampling.LANCZOS)
    return out
