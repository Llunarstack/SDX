"""Blend two RGB images with a named mode (normal/multiply/screen/overlay)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def blend(a: Image.Image, b: Image.Image, *, mode: str = "normal", opacity: float = 1.0) -> Image.Image:
    opacity = float(np.clip(opacity, 0.0, 1.0))
    aa = np.asarray(a.convert("RGB"), dtype=np.float32) / 255.0
    bb = np.asarray(b.convert("RGB").resize(a.size, Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    m = mode.lower()
    if m == "multiply":
        mixed = aa * bb
    elif m == "screen":
        mixed = 1.0 - (1.0 - aa) * (1.0 - bb)
    elif m == "overlay":
        mixed = np.where(aa < 0.5, 2 * aa * bb, 1 - 2 * (1 - aa) * (1 - bb))
    else:
        mixed = bb
    out = aa * (1 - opacity) + mixed * opacity
    return Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8), mode="RGB")
