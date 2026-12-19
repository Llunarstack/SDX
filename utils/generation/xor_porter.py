"""Porter-Duff XOR (exclusive regions)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def xor_porter(base: Image.Image, overlay: Image.Image) -> Image.Image:
    bg = np.asarray(base.convert("RGBA"), dtype=np.float32) / 255.0
    fg = np.asarray(overlay.convert("RGBA").resize(base.size, Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    ba, fa = bg[..., 3:4], fg[..., 3:4]
    out_a = ba * (1.0 - fa) + fa * (1.0 - ba)
    out_rgb = bg[..., :3] * ba * (1.0 - fa) + fg[..., :3] * fa * (1.0 - ba)
    out = np.concatenate([out_rgb, out_a], axis=-1) * 255.0
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGBA")
