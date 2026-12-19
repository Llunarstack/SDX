"""Spectral (frequency-shaped) noise for texture DNA / grain variants."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter


def spectral_noise(
    size: tuple[int, int],
    *,
    amount: float = 0.1,
    blur: float = 1.2,
    seed: int = 0,
) -> Image.Image:
    w, h = size
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.5, amount, size=(h, w)).astype(np.float32)
    img = Image.fromarray(np.clip(noise * 255, 0, 255).astype(np.uint8), mode="L")
    if blur > 0:
        img = img.filter(ImageFilter.GaussianBlur(radius=blur))
    return Image.merge("RGB", (img, img, img))


def blend_noise(image: Image.Image, *, amount: float = 0.08, seed: int = 0) -> Image.Image:
    base = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    n = np.asarray(spectral_noise(image.size, amount=0.5, seed=seed), dtype=np.float32) / 255.0
    out = np.clip(base * (1 - amount) + n * amount, 0, 1)
    return Image.fromarray((out * 255).astype(np.uint8), mode="RGB")
