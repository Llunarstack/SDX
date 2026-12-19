"""Return float center (cx, cy) of an image."""

from __future__ import annotations

from PIL import Image


def center_point(image: Image.Image) -> tuple[float, float]:
    w, h = image.size
    return (w - 1) / 2.0, (h - 1) / 2.0
