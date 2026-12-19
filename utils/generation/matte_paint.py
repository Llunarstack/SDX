"""Matte-paint helper: desaturate distance via vertical gradient."""

from __future__ import annotations

import numpy as np
from PIL import Image


def matte_paint(image: Image.Image, *, sky_desat: float = 0.55) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    h = arr.shape[0]
    a = float(min(1.0, max(0.0, sky_desat)))
    # Top of frame more desaturated (distant/skydome)
    w = np.linspace(a, 0.0, h, dtype=np.float32)[:, None, None]
    gray = arr.mean(axis=-1, keepdims=True)
    out = arr * (1.0 - w) + gray * w
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")
