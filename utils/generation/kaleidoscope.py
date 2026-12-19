"""Kaleidoscope by mirroring a quadrant."""

from __future__ import annotations

import numpy as np
from PIL import Image


def kaleidoscope(image: Image.Image) -> Image.Image:
    img = image.convert("RGB")
    w, h = img.size
    qw, qh = w // 2, h // 2
    if qw < 1 or qh < 1:
        return img.copy()
    quad = np.asarray(img.crop((0, 0, qw, qh)), dtype=np.uint8)
    top = np.concatenate([quad, np.flip(quad, axis=1)], axis=1)
    full = np.concatenate([top, np.flip(top, axis=0)], axis=0)
    # Pad/crop to original size
    out = np.zeros((h, w, 3), dtype=np.uint8)
    fh, fw = full.shape[:2]
    out[: min(h, fh), : min(w, fw)] = full[: min(h, fh), : min(w, fw)]
    return Image.fromarray(out, mode="RGB")
