"""Vertical mirror (top-bottom flip)."""

from __future__ import annotations

from PIL import Image, ImageOps


def mirror_v(image: Image.Image) -> Image.Image:
    return ImageOps.flip(image.convert("RGB"))
