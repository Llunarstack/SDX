"""Defensive RGB copy helper."""

from __future__ import annotations

from PIL import Image

from utils.generation.ensure_rgb import ensure_rgb


def copy_canvas(image: Image.Image) -> Image.Image:
    return ensure_rgb(image).copy()
