"""Separate temperature (blue↔amber) and tint (green↔magenta)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def temperature_tint(
    image: Image.Image,
    *,
    temperature: float = 0.0,
    tint: float = 0.0,
) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    t = float(temperature)
    g = float(tint)
    r = arr[..., 0] + 25.0 * t
    gg = arr[..., 1] + 25.0 * g
    b = arr[..., 2] - 25.0 * t
    out = np.stack([r, gg, b], axis=-1)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")
