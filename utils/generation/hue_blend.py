"""Approximate hue blend: keep base luma/sat direction, rotate toward overlay hue via channel remix."""

from __future__ import annotations

import numpy as np
from PIL import Image

from utils.generation.luminosity_blend import _luma


def hue_blend(base: Image.Image, overlay: Image.Image) -> Image.Image:
    """Cheap hue transfer: scale overlay to base luma (preserves overlay chroma ratios)."""
    a = np.asarray(base.convert("RGB"), dtype=np.float32)
    b = np.asarray(overlay.convert("RGB").resize(base.size, Image.Resampling.BILINEAR), dtype=np.float32)
    la, lb = _luma(a), _luma(b)
    scale = np.divide(la, np.maximum(lb, 1e-3), out=np.ones_like(la), where=lb > 1e-3)
    out = b * scale[..., None]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")
