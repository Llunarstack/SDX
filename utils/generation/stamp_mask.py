"""Stamp a foreground through a mask onto a background."""

from __future__ import annotations

import numpy as np
from PIL import Image


def stamp_mask(
    background: Image.Image,
    foreground: Image.Image,
    mask: Image.Image,
) -> Image.Image:
    bg = np.asarray(background.convert("RGB"), dtype=np.float32)
    fg = np.asarray(foreground.convert("RGB").resize(background.size, Image.Resampling.BILINEAR), dtype=np.float32)
    m = np.asarray(mask.convert("L").resize(background.size, Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    m = m[..., None]
    out = bg * (1.0 - m) + fg * m
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")
