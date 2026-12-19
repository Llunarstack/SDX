"""Add a solid-color border around an image."""

from __future__ import annotations

from PIL import Image, ImageOps


def border(
    image: Image.Image,
    *,
    width: int = 8,
    color: tuple[int, int, int] = (0, 0, 0),
) -> Image.Image:
    return ImageOps.expand(image.convert("RGB"), border=max(0, int(width)), fill=color)
