"""Mean across RGB channels → L image."""

from __future__ import annotations

import numpy as np
from PIL import Image


def channel_mean_image(image: Image.Image) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    mean = arr.mean(axis=2)
    return Image.fromarray(np.clip(mean + 0.5, 0, 255).astype(np.uint8), mode="L")
