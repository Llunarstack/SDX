"""Naive time stretch via resample (changes pitch — pair with pitch_shift to correct)."""

from __future__ import annotations

import numpy as np

from utils.audio.resample_linear import resample_linear


def time_stretch_naive(
    x: np.ndarray,
    *,
    rate: float = 1.0,
    sr: int = 48000,
) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    r = float(rate)
    if a.size == 0 or abs(r - 1.0) < 1e-9:
        return a.copy()
    if r <= 0:
        raise ValueError("rate must be positive")
    # rate>1 => faster => shorter
    src_sr = int(sr)
    dst_sr = max(1, int(round(src_sr / r)))
    return resample_linear(a, src_sr=src_sr, dst_sr=dst_sr)
