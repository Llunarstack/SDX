"""Vivid light: color burn/dodge depending on blend > 0.5."""

from __future__ import annotations

import numpy as np
from PIL import Image


def blend_rgb_vivid_light(a: Image.Image, b: Image.Image) -> Image.Image:
    base = np.asarray(a.convert("RGB"), dtype=np.float32) / 255.0
    blend = np.asarray(b.convert("RGB").resize(a.size), dtype=np.float32) / 255.0
    dodge = np.where(blend >= 1.0 - 1e-8, 1.0, np.clip(base / (1.0 - blend + 1e-8), 0.0, 1.0))
    burn = np.where(blend <= 1e-8, 0.0, 1.0 - np.clip((1.0 - base) / (blend + 1e-8), 0.0, 1.0))
    out = np.where(blend > 0.5, dodge, burn)
    return Image.fromarray(np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8), mode="RGB")
