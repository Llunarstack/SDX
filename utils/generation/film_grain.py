"""Add monochrome film grain noise."""

from __future__ import annotations

import numpy as np
from PIL import Image


def film_grain(
    image: Image.Image,
    *,
    amount: float = 12.0,
    seed: int = 0,
) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    rng = np.random.default_rng(int(seed))
    noise = rng.normal(0.0, float(amount), size=arr.shape[:2]).astype(np.float32)
    out = arr + noise[..., None]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")
