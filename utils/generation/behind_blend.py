"""Behind blend: place overlay only where base alpha is low (RGBA)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def behind_blend(base: Image.Image, overlay: Image.Image) -> Image.Image:
    bg = np.asarray(base.convert("RGBA"), dtype=np.float32)
    fg = np.asarray(overlay.convert("RGBA").resize(base.size, Image.Resampling.BILINEAR), dtype=np.float32)
    ba = bg[..., 3:4] / 255.0
    fa = fg[..., 3:4] / 255.0
    # paint overlay behind: where base is transparent
    out_a = ba + fa * (1.0 - ba)
    out_rgb = np.where(
        out_a <= 1e-6,
        0.0,
        (bg[..., :3] * ba + fg[..., :3] * fa * (1.0 - ba)) / np.maximum(out_a, 1e-6),
    )
    out = np.concatenate([out_rgb, out_a * 255.0], axis=-1)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGBA")
