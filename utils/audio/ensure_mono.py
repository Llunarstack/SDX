"""Ensure mono: average stereo or pass through 1D."""

from __future__ import annotations

import numpy as np

from utils.audio.stereo_to_mono import stereo_to_mono


def ensure_mono(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    if a.ndim == 1:
        return a.copy()
    return stereo_to_mono(a)
