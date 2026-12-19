"""Fill small holes in a binary mask (morphological close via grow then erode)."""

from __future__ import annotations

from PIL import Image

from utils.generation.mask_grow import grow_mask


def fill_holes(mask: Image.Image, *, radius: int = 1) -> Image.Image:
    if radius <= 0:
        return mask.convert("L")
    grown = grow_mask(mask, pixels=radius)
    return grow_mask(grown, pixels=-radius)
