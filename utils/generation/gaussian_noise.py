"""Add deterministic Gaussian noise to an RGB image."""

from __future__ import annotations

import numpy as np
from PIL import Image


def add_gaussian_noise(
    img: Image.Image,
    *,
    sigma: float = 8.0,
    seed: int = 0,
) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    noise = rng.normal(0.0, sigma, size=arr.shape).astype(np.float32)
    out = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")
