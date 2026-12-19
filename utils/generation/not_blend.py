"""Bitwise NOT of base, then OR with overlay (poster glitch)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def not_blend(base: Image.Image, overlay: Image.Image | None = None) -> Image.Image:
    a = np.asarray(base.convert("RGB"), dtype=np.uint8)
    inv = np.bitwise_not(a)
    if overlay is None:
        return Image.fromarray(inv, mode="RGB")
    b = np.asarray(overlay.convert("RGB").resize(base.size, Image.Resampling.NEAREST), dtype=np.uint8)
    return Image.fromarray(np.bitwise_or(inv, b), mode="RGB")
