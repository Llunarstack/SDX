"""Apply rounded-corner alpha mask to an image."""

from __future__ import annotations

from PIL import Image, ImageDraw


def round_corners(img: Image.Image, *, radius: int = 16) -> Image.Image:
    if radius <= 0:
        return img.convert("RGBA")
    rgba = img.convert("RGBA")
    w, h = rgba.size
    radius = min(radius, w // 2, h // 2)
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    draw.rounded_rectangle([0, 0, w - 1, h - 1], radius=radius, fill=255)
    out = rgba.copy()
    out.putalpha(mask)
    return out
