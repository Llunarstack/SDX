"""Image diagonal length in pixels."""

from __future__ import annotations

import math

from PIL import Image


def diagonal(image: Image.Image) -> float:
    w, h = image.size
    return math.hypot(float(w), float(h))
