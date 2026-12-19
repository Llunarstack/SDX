"""Edge-aware sharpen: unsharp mask weighted by an edge map."""

from __future__ import annotations

import numpy as np
from PIL import Image

from utils.generation.edge_detect import edge_detect
from utils.generation.unsharp import unsharp_mask


def sharpen_edges(image: Image.Image, *, amount: float = 0.8) -> Image.Image:
    sharp = unsharp_mask(image, amount=amount)
    edges = np.asarray(edge_detect(image).convert("L"), dtype=np.float32)[..., None] / 255.0
    a = np.asarray(image.convert("RGB"), dtype=np.float32)
    b = np.asarray(sharp, dtype=np.float32)
    out = a * (1 - edges) + b * edges
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")
