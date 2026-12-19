"""Return PIL image mode string."""

from __future__ import annotations

from PIL import Image


def mode_of(image: Image.Image) -> str:
    return str(image.mode)
