"""Classic sepia tone matrix."""

from __future__ import annotations

import numpy as np
from PIL import Image


def sepia(image: Image.Image, *, amount: float = 1.0) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    a = float(min(1.0, max(0.0, amount)))
    tr = 0.393 * arr[..., 0] + 0.769 * arr[..., 1] + 0.189 * arr[..., 2]
    tg = 0.349 * arr[..., 0] + 0.686 * arr[..., 1] + 0.168 * arr[..., 2]
    tb = 0.272 * arr[..., 0] + 0.534 * arr[..., 1] + 0.131 * arr[..., 2]
    sep = np.stack([tr, tg, tb], axis=-1)
    out = arr * (1 - a) + sep * a
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")
