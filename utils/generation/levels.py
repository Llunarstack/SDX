"""Input/output levels remap (black/white points)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def levels(
    image: Image.Image,
    *,
    in_black: float = 0.0,
    in_white: float = 255.0,
    gamma: float = 1.0,
    out_black: float = 0.0,
    out_white: float = 255.0,
) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    ib = float(in_black)
    iw = max(ib + 1e-6, float(in_white))
    x = np.clip((arr - ib) / (iw - ib), 0.0, 1.0)
    g = max(1e-6, float(gamma))
    x = np.power(x, 1.0 / g)
    out = out_black + x * (float(out_white) - float(out_black))
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")
