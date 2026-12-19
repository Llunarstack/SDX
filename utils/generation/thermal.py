"""Thermal / heat-map false color from luminance."""

from __future__ import annotations

import numpy as np
from PIL import Image


def thermal(image: Image.Image) -> Image.Image:
    luma = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    # blue -> cyan -> green -> yellow -> red
    r = np.clip((luma - 0.5) * 2.0, 0, 1)
    g = np.clip(1.0 - np.abs(luma - 0.5) * 2.0, 0, 1)
    b = np.clip((0.5 - luma) * 2.0, 0, 1)
    out = np.stack([r, g, b], axis=-1)
    return Image.fromarray((out * 255).astype(np.uint8), mode="RGB")
