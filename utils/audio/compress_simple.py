"""Simple downward compressor (sample-peak based)."""

from __future__ import annotations

import numpy as np


def compress_simple(
    x: np.ndarray,
    *,
    threshold: float = 0.5,
    ratio: float = 4.0,
) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    thr = max(1e-9, float(threshold))
    r = max(1.0, float(ratio))
    mag = np.abs(a)
    over = mag > thr
    # output = thr + (mag-thr)/ratio
    compressed = thr + (mag - thr) / r
    new_mag = np.where(over, compressed, mag)
    sign = np.sign(a)
    sign = np.where(sign == 0, 1.0, sign)
    return (sign * new_mag).astype(np.float32)
