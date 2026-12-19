"""Comic ink: posterize + hard edges."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from utils.generation.posterize import posterize


def comic_ink(image: Image.Image, *, bits: int = 3) -> Image.Image:
    flat = posterize(image, bits=bits)
    edges = ImageOps.invert(image.convert("L").filter(ImageFilter.FIND_EDGES))
    e = np.asarray(edges, dtype=np.float32)
    mask = (e < 180).astype(np.float32)[..., None]
    arr = np.asarray(flat, dtype=np.float32)
    out = arr * (1.0 - mask)  # ink lines black
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")
