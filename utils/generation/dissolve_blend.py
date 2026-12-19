"""Random dissolve between two images (seeded)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def dissolve_blend(
    base: Image.Image,
    overlay: Image.Image,
    *,
    amount: float = 0.5,
    seed: int = 0,
) -> Image.Image:
    a = np.asarray(base.convert("RGB"), dtype=np.uint8)
    b = np.asarray(overlay.convert("RGB").resize(base.size, Image.Resampling.BILINEAR), dtype=np.uint8)
    rng = np.random.default_rng(seed)
    mask = rng.random(a.shape[:2]) < float(min(1.0, max(0.0, amount)))
    out = a.copy()
    out[mask] = b[mask]
    return Image.fromarray(out, mode="RGB")
