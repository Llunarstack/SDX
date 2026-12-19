"""Scale to cover target size then center-crop."""

from __future__ import annotations

from PIL import Image


def fit_cover(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    img = image.convert("RGB")
    tw, th = int(size[0]), int(size[1])
    if tw < 1 or th < 1:
        raise ValueError("size must be positive")
    w, h = img.size
    scale = max(tw / w, th / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    scaled = img.resize((nw, nh), Image.Resampling.LANCZOS)
    left = (nw - tw) // 2
    top = (nh - th) // 2
    return scaled.crop((left, top, left + tw, top + th))
