"""Sobel-like edge magnitude via Pillow FIND_EDGES."""

from __future__ import annotations

from PIL import Image, ImageFilter, ImageOps


def edge_detect(image: Image.Image, *, invert: bool = False) -> Image.Image:
    edges = image.convert("L").filter(ImageFilter.FIND_EDGES)
    if invert:
        edges = ImageOps.invert(edges)
    return edges.convert("RGB")
