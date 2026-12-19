"""Night-vision green phosphor look."""

from __future__ import annotations

import numpy as np
from PIL import Image


def night_vision(image: Image.Image, *, grain: float = 8.0, seed: int = 0) -> Image.Image:
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    rng = np.random.default_rng(int(seed))
    noisy = gray + rng.normal(0.0, float(grain), size=gray.shape)
    g = np.clip(noisy, 0, 255)
    # Green phosphor with slight falloff in R/B
    out = np.stack([g * 0.15, g, g * 0.2], axis=-1)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")
