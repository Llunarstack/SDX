"""Apply a 3×3 color matrix (sepia / custom) to an RGB image."""

from __future__ import annotations

import numpy as np
from PIL import Image

SEPIA = (
    (0.393, 0.769, 0.189),
    (0.349, 0.686, 0.168),
    (0.272, 0.534, 0.131),
)


def apply_color_matrix(
    img: Image.Image,
    matrix: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]] = SEPIA,
) -> Image.Image:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    m = np.asarray(matrix, dtype=np.float32)
    out = arr @ m.T
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")
