"""Uniform scale by factor around center (with canvas resize)."""

from __future__ import annotations

from PIL import Image


def scale_uniform(image: Image.Image, *, factor: float = 1.0) -> Image.Image:
    img = image.convert("RGB")
    f = float(factor)
    if f <= 0:
        raise ValueError("factor must be positive")
    w, h = img.size
    nw, nh = max(1, int(round(w * f))), max(1, int(round(h * f)))
    return img.resize((nw, nh), Image.Resampling.LANCZOS)
