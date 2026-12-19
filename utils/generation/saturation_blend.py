"""Saturation blend: keep base hue/luma, take overlay saturation (via desaturate mix)."""

from __future__ import annotations

import numpy as np
from PIL import Image

from utils.generation.luminosity_blend import _luma


def saturation_blend(base: Image.Image, overlay: Image.Image) -> Image.Image:
    a = np.asarray(base.convert("RGB"), dtype=np.float32)
    b = np.asarray(overlay.convert("RGB").resize(base.size, Image.Resampling.BILINEAR), dtype=np.float32)
    # saturation proxy: distance from gray
    ga = _luma(a)[..., None]
    gb = _luma(b)[..., None]
    sb = np.linalg.norm(b - gb, axis=-1, keepdims=True)
    direction = a - ga
    dir_norm = np.linalg.norm(direction, axis=-1, keepdims=True)
    unit = np.divide(direction, np.maximum(dir_norm, 1e-3), out=np.zeros_like(direction), where=dir_norm > 1e-3)
    out = ga + unit * sb
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")
