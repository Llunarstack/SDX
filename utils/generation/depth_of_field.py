"""Fake DOF: blur by depth distance from a focal plane."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter


def apply_dof(
    image: Image.Image,
    depth: Image.Image,
    *,
    focus: float = 0.5,
    strength: float = 2.5,
    nearer_is_higher: bool = True,
) -> Image.Image:
    rgb = image.convert("RGB")
    d = np.asarray(depth.convert("L").resize(rgb.size, Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    if not nearer_is_higher:
        d = 1.0 - d
    dist = np.abs(d - focus)
    # Two blur levels blended by distance
    soft = rgb.filter(ImageFilter.GaussianBlur(radius=max(0.5, strength)))
    softer = rgb.filter(ImageFilter.GaussianBlur(radius=max(1.0, strength * 2.2)))
    a = np.asarray(rgb, dtype=np.float32)
    b = np.asarray(soft, dtype=np.float32)
    c = np.asarray(softer, dtype=np.float32)
    w1 = np.clip(dist * 2.0, 0, 1)[..., None]
    w2 = np.clip((dist - 0.35) * 2.5, 0, 1)[..., None]
    out = a * (1 - w1) + b * (w1 * (1 - w2)) + c * w2
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")
