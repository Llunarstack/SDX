"""Hard mix blend (thresholded vivid light)."""

from __future__ import annotations

import numpy as np
from PIL import Image

from utils.generation.vivid_light import vivid_light


def hard_mix(base: Image.Image, overlay: Image.Image) -> Image.Image:
    viv = vivid_light(base, overlay)
    arr = np.asarray(viv, dtype=np.uint8)
    out = np.where(arr < 128, 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")
