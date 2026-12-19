"""Soft glow from a binary/L mask via repeated box blur (CPU)."""

from __future__ import annotations

from PIL import Image, ImageFilter


def glow_mask(
    mask: Image.Image,
    *,
    radius: int = 4,
    passes: int = 2,
    gain: float = 1.0,
) -> Image.Image:
    """Return L-mode soft glow; ``gain`` scales then clips to 255."""
    g = mask.convert("L")
    for _ in range(max(1, passes)):
        g = g.filter(ImageFilter.GaussianBlur(radius=max(0, radius)))
    if gain != 1.0:
        import numpy as np

        arr = np.asarray(g, dtype=np.float32) * float(gain)
        g = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L")
    return g
