"""Crossfade two images by opacity t in [0,1]."""

from __future__ import annotations

import numpy as np
from PIL import Image


def crossfade(a: Image.Image, b: Image.Image, t: float) -> Image.Image:
    t = float(np.clip(t, 0.0, 1.0))
    aa = np.asarray(a.convert("RGB"), dtype=np.float32)
    bb = np.asarray(b.convert("RGB").resize(a.size, Image.Resampling.LANCZOS), dtype=np.float32)
    out = aa * (1 - t) + bb * t
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")
