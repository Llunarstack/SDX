"""Placeholder: return image unchanged (orientation already applied by Pillow open in most paths)."""

from __future__ import annotations

from PIL import Image


def exif_orientation_noop(image: Image.Image) -> Image.Image:
    return image.copy()
