"""Resize so max side equals target (preserve aspect)."""

from __future__ import annotations

from PIL import Image


def resize_max(image: Image.Image, max_side: int) -> Image.Image:
    img = image.convert("RGB")
    w, h = img.size
    m = max(w, h)
    if m == max_side or m == 0:
        return img
    scale = max_side / float(m)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    return img.resize((nw, nh), Image.Resampling.LANCZOS)
