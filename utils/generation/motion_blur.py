"""Directional motion blur via repeated offset composites."""

from __future__ import annotations

import numpy as np
from PIL import Image


def motion_blur(
    image: Image.Image,
    *,
    length: int = 9,
    angle_deg: float = 0.0,
) -> Image.Image:
    img = image.convert("RGB")
    n = max(1, int(length))
    if n == 1:
        return img.copy()
    rad = float(angle_deg) * np.pi / 180.0
    dx = np.cos(rad)
    dy = np.sin(rad)
    acc = np.zeros((*img.size[::-1], 3), dtype=np.float32)
    for i in range(n):
        t = i - (n - 1) / 2.0
        ox = int(round(t * dx))
        oy = int(round(t * dy))
        shifted = img.transform(img.size, Image.Transform.AFFINE, (1, 0, -ox, 0, 1, -oy))
        acc += np.asarray(shifted, dtype=np.float32)
    acc /= float(n)
    return Image.fromarray(np.clip(acc, 0, 255).astype(np.uint8), mode="RGB")
