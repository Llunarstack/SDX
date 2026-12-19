"""Flatten RGBA onto a solid background."""

from __future__ import annotations

from PIL import Image


def rgba_to_rgb(
    image: Image.Image,
    *,
    background: tuple[int, int, int] = (255, 255, 255),
) -> Image.Image:
    rgba = image.convert("RGBA")
    bg = Image.new("RGB", rgba.size, background)
    return Image.alpha_composite(bg.convert("RGBA"), rgba).convert("RGB")
