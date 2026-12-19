"""X-ray style invert + blue-cyan cast."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps


def xray_look(image: Image.Image) -> Image.Image:
    inv = ImageOps.invert(image.convert("L"))
    g = np.asarray(inv, dtype=np.float32)
    out = np.stack([g * 0.35, g * 0.75, g], axis=-1)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")
