"""Resize so the longest side equals target."""

from __future__ import annotations

from PIL import Image

from utils.generation.longest_side import longest_side


def scale_to_long_side(image: Image.Image, target: int) -> Image.Image:
    img = image.convert("RGB")
    t = max(1, int(target))
    long = longest_side(img)
    if long == 0:
        return img.copy()
    factor = t / float(long)
    nw = max(1, int(round(img.width * factor)))
    nh = max(1, int(round(img.height * factor)))
    return img.resize((nw, nh), Image.Resampling.LANCZOS)
