"""Blend two frames with a constant alpha (dissolve)."""

from __future__ import annotations

from PIL import Image


def blend_frames(a: Image.Image, b: Image.Image, *, alpha: float = 0.5) -> Image.Image:
    """``out = (1-alpha)*a + alpha*b``; ``alpha`` in [0,1]."""
    alpha = float(min(1.0, max(0.0, alpha)))
    if a.size != b.size:
        b = b.resize(a.size, Image.Resampling.BILINEAR)
    return Image.blend(a.convert("RGB"), b.convert("RGB"), alpha)
