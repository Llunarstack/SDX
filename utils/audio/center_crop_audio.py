"""Center-crop mono to n samples."""

from __future__ import annotations

import numpy as np

from utils.audio.trim_to_length import trim_to_length


def center_crop_audio(x: np.ndarray, n: int) -> np.ndarray:
    return trim_to_length(x, int(n), mode="center")
