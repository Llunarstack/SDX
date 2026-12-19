"""Resize to exact size (may distort aspect)."""

from __future__ import annotations

from PIL import Image


def resize_exact(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    return image.convert("RGB").resize((int(size[0]), int(size[1])), Image.Resampling.LANCZOS)
