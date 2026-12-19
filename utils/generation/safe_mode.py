"""Convert any PIL mode to a safe RGB working copy."""

from __future__ import annotations

from PIL import Image

from utils.generation.ensure_rgb import ensure_rgb


def safe_mode(image: Image.Image) -> Image.Image:
    return ensure_rgb(image)
