"""Pad or crop to a square of given size (cover+center)."""

from __future__ import annotations

from PIL import Image

from utils.generation.expand_canvas import expand_canvas
from utils.generation.fit_cover import fit_cover


def fit_square(image: Image.Image, size: int, *, mode: str = "cover") -> Image.Image:
    s = max(1, int(size))
    if mode == "pad":
        return expand_canvas(image, (s, s))
    return fit_cover(image, (s, s))
