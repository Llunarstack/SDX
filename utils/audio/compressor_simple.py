"""Simple peak compressor (sample-wise soft)."""

from __future__ import annotations

import numpy as np


def compressor_simple(
    x: np.ndarray,
    threshold: float = 0.5,
    ratio: float = 4.0,
) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    thr = abs(float(threshold))
    r = max(1.0, float(ratio))
    out = a.copy()
    for i, sample in enumerate(a):
        mag = abs(float(sample))
        if mag <= thr:
            continue
        excess = mag - thr
        new_mag = thr + excess / r
        out[i] = np.sign(sample) * new_mag
    return out.astype(np.float32)
