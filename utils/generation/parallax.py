"""2.5D parallax preview from RGB + depth (CPU composite, not a 3D engine)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def parallax_shift(
    image: Image.Image,
    depth: Image.Image,
    *,
    dx: float = 4.0,
    dy: float = 0.0,
    nearer_is_higher: bool = True,
) -> Image.Image:
    """Shift pixels proportional to depth; holes filled with edge clamp."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    d = np.asarray(depth.convert("L").resize(image.size, Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    if not nearer_is_higher:
        d = 1.0 - d
    h, w = d.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sx = np.clip(xx + dx * (d - 0.5) * 2.0, 0, w - 1).astype(np.int32)
    sy = np.clip(yy + dy * (d - 0.5) * 2.0, 0, h - 1).astype(np.int32)
    out = rgb[sy, sx]
    return Image.fromarray(out.astype(np.uint8), mode="RGB")
