"""Z-score normalize luma pixels to float image array."""

from __future__ import annotations

import numpy as np
from PIL import Image

from utils.audio.zscore_signal import zscore_signal


def luma_zscore(image: Image.Image) -> np.ndarray:
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    flat = zscore_signal(gray.reshape(-1))
    return flat.reshape(gray.shape).astype(np.float32)
