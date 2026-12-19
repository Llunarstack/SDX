"""Return image.format or None."""

from __future__ import annotations

from PIL import Image


def format_of(image: Image.Image) -> str | None:
    return image.format
