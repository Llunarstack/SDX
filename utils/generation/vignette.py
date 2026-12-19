"""Radial vignette darkening toward edges."""

from __future__ import annotations

import numpy as np
from PIL import Image


def vignette(
    image: Image.Image,
    *,
    strength: float = 0.55,
    softness: float = 0.45,
) -> Image.Image:
    img = image.convert("RGB")
    arr = np.asarray(img, dtype=np.float32)
    h, w = arr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    rx = max(cx, 1.0)
    ry = max(cy, 1.0)
    r = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    soft = max(1e-6, float(softness))
    falloff = np.clip((r - (1.0 - soft)) / soft, 0.0, 1.0)
    factor = 1.0 - float(strength) * falloff
    out = arr * factor[..., None]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")


# Earlier name, still imported by look_stack, film_dna and wave 27; same signature and behaviour.
apply_vignette = vignette
