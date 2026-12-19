"""Porter-Duff source-out: overlay outside base."""

from __future__ import annotations

import numpy as np
from PIL import Image


def src_out(base: Image.Image, overlay: Image.Image) -> Image.Image:
    bg = np.asarray(base.convert("RGBA"), dtype=np.float32) / 255.0
    fg = np.asarray(overlay.convert("RGBA").resize(base.size, Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    ba, fa = bg[..., 3:4], fg[..., 3:4]
    out_a = fa * (1.0 - ba)
    out_rgb = fg[..., :3] * out_a
    out = np.concatenate([out_rgb, out_a], axis=-1) * 255.0
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGBA")
