"""Simple expander: reduce gain below threshold."""

from __future__ import annotations

import numpy as np


def expand_simple(
    x: np.ndarray,
    *,
    threshold: float = 0.2,
    ratio: float = 2.0,
) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    thr = max(1e-9, float(threshold))
    r = max(1.0, float(ratio))
    mag = np.abs(a)
    below = mag < thr
    # mag_out = thr * (mag/thr)^ratio
    with np.errstate(divide="ignore", invalid="ignore"):
        expanded = thr * np.power(np.maximum(mag, 1e-12) / thr, r)
    new_mag = np.where(below, expanded, mag)
    sign = np.where(a >= 0, 1.0, -1.0)
    return (sign * new_mag).astype(np.float32)
