"""Stretch luminance contrast to fill nearly [0,255] (simple autolevel)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def auto_contrast(img: Image.Image, *, cutoff: float = 0.02) -> Image.Image:
    """Percentile cutoff then linear stretch per channel."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    out = np.empty_like(arr)
    lo_p = 100.0 * cutoff
    hi_p = 100.0 * (1.0 - cutoff)
    for c in range(3):
        ch = arr[..., c]
        lo, hi = np.percentile(ch, [lo_p, hi_p])
        if hi <= lo + 1e-6:
            out[..., c] = ch
        else:
            out[..., c] = (ch - lo) * (255.0 / (hi - lo))
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")
