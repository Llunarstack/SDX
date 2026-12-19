"""Alias: peak_normalize_stereo."""

from __future__ import annotations

import numpy as np

from utils.audio.peak_normalize_stereo import peak_normalize_stereo


def normalize_peak_stereo(x: np.ndarray, *, peak: float = 1.0) -> np.ndarray:
    return peak_normalize_stereo(x, peak=peak)
