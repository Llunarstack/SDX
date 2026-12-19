"""Return width/height aspect ratio."""

from __future__ import annotations

from PIL import Image


def aspect_of(image: Image.Image) -> float:
    w, h = image.size
    if h == 0:
        return 0.0
    return float(w) / float(h)
