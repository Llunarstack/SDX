"""Horizontal mirror (left-right flip)."""

from __future__ import annotations

from PIL import Image, ImageOps


def mirror_h(image: Image.Image) -> Image.Image:
    return ImageOps.mirror(image.convert("RGB"))
