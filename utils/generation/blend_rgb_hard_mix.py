"""Hard mix: thresholded vivid light to 0/1."""

from __future__ import annotations

import numpy as np
from PIL import Image

from utils.generation.blend_rgb_vivid_light import blend_rgb_vivid_light


def blend_rgb_hard_mix(a: Image.Image, b: Image.Image) -> Image.Image:
    vivid = blend_rgb_vivid_light(a, b)
    arr = np.asarray(vivid, dtype=np.uint8)
    out = np.where(arr < 128, 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")
