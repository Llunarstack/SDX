"""Film grain overlay for Film DNA apply path."""

from __future__ import annotations

import numpy as np
from PIL import Image


def add_grain(
    image: Image.Image,
    *,
    amount: float = 0.08,
    seed: int = 0,
    monochrome: bool = True,
) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    rng = np.random.default_rng(seed)
    if monochrome:
        n = rng.normal(0.0, amount, size=arr.shape[:2]).astype(np.float32)
        noise = n[..., None]
    else:
        noise = rng.normal(0.0, amount, size=arr.shape).astype(np.float32)
    out = np.clip(arr + noise, 0.0, 1.0)
    return Image.fromarray((out * 255).astype(np.uint8), mode="RGB")
