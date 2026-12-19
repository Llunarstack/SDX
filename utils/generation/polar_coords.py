"""Polar / cartesian warp for experimental composition."""

from __future__ import annotations

import numpy as np
from PIL import Image


def to_polar(image: Image.Image) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    h, w = arr.shape[:2]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Map output (x=angle, y=radius) — here we sample polar into cartesian grid
    dx = xx - cx
    dy = yy - cy
    r = np.sqrt(dx * dx + dy * dy)
    r_max = np.sqrt(cx * cx + cy * cy) + 1e-6
    theta = (np.arctan2(dy, dx) + np.pi) / (2 * np.pi)  # 0..1
    src_x = np.clip((theta * (w - 1)).astype(np.int32), 0, w - 1)
    src_y = np.clip((r / r_max * (h - 1)).astype(np.int32), 0, h - 1)
    return Image.fromarray(arr[src_y, src_x], mode="RGB")
