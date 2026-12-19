"""Ensure image is RGBA."""

from __future__ import annotations

from PIL import Image


def ensure_rgba(image: Image.Image) -> Image.Image:
    return image.convert("RGBA")
