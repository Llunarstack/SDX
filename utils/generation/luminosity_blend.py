"""Keep base color, take overlay luminosity (HSL-ish via luma)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def _luma(arr: np.ndarray) -> np.ndarray:
    return 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]


def luminosity_blend(base: Image.Image, overlay: Image.Image) -> Image.Image:
    a = np.asarray(base.convert("RGB"), dtype=np.float32)
    b = np.asarray(overlay.convert("RGB").resize(base.size, Image.Resampling.BILINEAR), dtype=np.float32)
    la, lb = _luma(a), _luma(b)
    # scale base chroma toward overlay luma
    scale = np.divide(lb, np.maximum(la, 1e-3), out=np.ones_like(la), where=la > 1e-3)
    out = a * scale[..., None]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")
