"""Apply gamma encoding/decoding curve."""

from __future__ import annotations

import numpy as np
from PIL import Image


def gamma_correct(image: Image.Image, *, gamma: float = 2.2) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    g = max(1e-6, float(gamma))
    out = np.power(np.clip(arr, 0, 1), 1.0 / g) * 255.0
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")
