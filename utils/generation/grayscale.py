"""Convert to RGB grayscale via luminance."""

from __future__ import annotations

import numpy as np
from PIL import Image


def grayscale(image: Image.Image) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    y = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    out = np.stack([y, y, y], axis=-1)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")
