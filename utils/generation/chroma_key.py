"""Chroma key / green-screen matte v0 for layer isolation."""

from __future__ import annotations

import numpy as np
from PIL import Image


def chroma_matte(
    image: Image.Image,
    *,
    key_rgb: tuple[int, int, int] = (0, 177, 64),
    threshold: float = 40.0,
    softness: float = 20.0,
) -> Image.Image:
    """Return L mask where 255 = keep (not key), 0 = keyed out."""
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    key = np.array(key_rgb, dtype=np.float32)
    dist = np.linalg.norm(arr - key[None, None, :], axis=2)
    # Soft falloff
    t0, t1 = threshold, threshold + max(1.0, softness)
    alpha = np.clip((dist - t0) / (t1 - t0), 0.0, 1.0)
    return Image.fromarray((alpha * 255).astype(np.uint8), mode="L")


def apply_matte(image: Image.Image, matte: Image.Image, *, background: tuple[int, int, int] = (0, 0, 0)) -> Image.Image:
    base = image.convert("RGBA")
    m = matte.convert("L").resize(base.size, Image.Resampling.BILINEAR)
    r, g, b, _ = base.split()
    bg = Image.new("RGBA", base.size, (*background, 255))
    composed = Image.composite(Image.merge("RGBA", (r, g, b, m)), bg, m)
    return composed.convert("RGB")
