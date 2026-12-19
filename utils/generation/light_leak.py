"""Analog light leak overlay along an edge."""

from __future__ import annotations

import numpy as np
from PIL import Image


def light_leak(
    image: Image.Image,
    *,
    side: str = "left",
    color: tuple[int, int, int] = (255, 140, 60),
    strength: float = 0.45,
    width_frac: float = 0.25,
) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    h, w = arr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if side == "left":
        t = 1.0 - np.clip(xx / max(1, w * width_frac), 0, 1)
    elif side == "right":
        t = 1.0 - np.clip((w - 1 - xx) / max(1, w * width_frac), 0, 1)
    elif side == "top":
        t = 1.0 - np.clip(yy / max(1, h * width_frac), 0, 1)
    else:
        t = 1.0 - np.clip((h - 1 - yy) / max(1, h * width_frac), 0, 1)
    c = np.array(color, dtype=np.float32) / 255.0
    out = arr * (1 - t[..., None] * strength) + c * (t[..., None] * strength)
    return Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8), mode="RGB")
