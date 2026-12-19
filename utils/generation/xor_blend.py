"""Bitwise XOR blend on 8-bit RGB (glitch aesthetic)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def xor_blend(base: Image.Image, overlay: Image.Image) -> Image.Image:
    a = np.asarray(base.convert("RGB"), dtype=np.uint8)
    b = np.asarray(overlay.convert("RGB").resize(base.size, Image.Resampling.NEAREST), dtype=np.uint8)
    return Image.fromarray(np.bitwise_xor(a, b), mode="RGB")
