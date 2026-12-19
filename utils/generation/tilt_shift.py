"""Fake tilt-shift: blur outside a horizontal band."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter


def tilt_shift(
    image: Image.Image,
    *,
    focus_y: float = 0.5,
    band: float = 0.2,
    blur_radius: float = 4.0,
) -> Image.Image:
    img = image.convert("RGB")
    blur = img.filter(ImageFilter.GaussianBlur(radius=float(blur_radius)))
    sharp = np.asarray(img, dtype=np.float32)
    soft = np.asarray(blur, dtype=np.float32)
    h = sharp.shape[0]
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    cy = float(focus_y)
    half = max(1e-3, float(band) * 0.5)
    # 0 inside band, 1 outside
    dist = np.abs(yy - cy)
    w = np.clip((dist - half) / half, 0.0, 1.0)
    out = sharp * (1.0 - w) + soft * w
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")
