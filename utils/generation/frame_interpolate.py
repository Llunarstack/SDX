"""Linear frame interpolation between two images (not optical flow)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def lerp_frames(a: Image.Image, b: Image.Image, *, n: int = 3) -> list[Image.Image]:
    """Return ``n`` in-between frames (excluding endpoints)."""
    if n <= 0:
        return []
    aa = np.asarray(a.convert("RGB"), dtype=np.float32)
    bb = np.asarray(b.convert("RGB").resize(a.size, Image.Resampling.LANCZOS), dtype=np.float32)
    out: list[Image.Image] = []
    for i in range(1, n + 1):
        t = i / (n + 1)
        mix = aa * (1 - t) + bb * t
        out.append(Image.fromarray(np.clip(mix, 0, 255).astype(np.uint8), mode="RGB"))
    return out
