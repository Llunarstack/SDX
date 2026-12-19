"""False-color thermal palette from luminance."""

from __future__ import annotations

import numpy as np
from PIL import Image


def thermal_look(image: Image.Image) -> Image.Image:
    gray = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    # Blue → cyan → yellow → red
    r = np.clip(1.5 * gray - 0.2, 0, 1)
    g = np.clip(1.5 * (1 - np.abs(gray - 0.5) * 2), 0, 1)
    b = np.clip(1.2 * (1 - gray) - 0.1, 0, 1)
    out = np.stack([r, g, b], axis=-1) * 255.0
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")
