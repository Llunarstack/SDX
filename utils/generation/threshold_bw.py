"""Hard black/white threshold on luminance."""

from __future__ import annotations

import numpy as np
from PIL import Image


def threshold_bw(image: Image.Image, *, threshold: int = 128) -> Image.Image:
    gray = np.asarray(image.convert("L"), dtype=np.uint8)
    bw = np.where(gray >= int(threshold), 255, 0).astype(np.uint8)
    return Image.fromarray(bw, mode="L").convert("RGB")
