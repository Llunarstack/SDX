"""Porter-Duff source-atop: overlay only where base is opaque."""

from __future__ import annotations

import numpy as np
from PIL import Image


def src_atop(base: Image.Image, overlay: Image.Image) -> Image.Image:
    bg = np.asarray(base.convert("RGBA"), dtype=np.float32)
    fg = np.asarray(overlay.convert("RGBA").resize(base.size, Image.Resampling.BILINEAR), dtype=np.float32)
    ba = bg[..., 3:4] / 255.0
    fa = fg[..., 3:4] / 255.0
    out_rgb = fg[..., :3] * fa * ba + bg[..., :3] * ba * (1.0 - fa)
    out_a = ba * 255.0
    out = np.concatenate([out_rgb, out_a], axis=-1)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGBA")
