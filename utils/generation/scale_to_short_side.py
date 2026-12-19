"""Resize so the shortest side equals target."""

from __future__ import annotations

from PIL import Image

from utils.generation.shortest_side import shortest_side


def scale_to_short_side(image: Image.Image, target: int) -> Image.Image:
    img = image.convert("RGB")
    t = max(1, int(target))
    short = shortest_side(img)
    if short == 0:
        return img.copy()
    factor = t / float(short)
    nw = max(1, int(round(img.width * factor)))
    nh = max(1, int(round(img.height * factor)))
    return img.resize((nw, nh), Image.Resampling.LANCZOS)
