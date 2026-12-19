"""Simple peak compressor (sample-by-sample gain computer)."""

from __future__ import annotations

import numpy as np


def compressor(
    x: np.ndarray,
    *,
    threshold: float = 0.5,
    ratio: float = 4.0,
    makeup: float = 1.0,
) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    if ratio < 1.0:
        raise ValueError("ratio must be >= 1")
    out = np.empty_like(a)
    thr = float(threshold)
    for i, sample in enumerate(a):
        mag = abs(float(sample))
        if mag <= thr:
            out[i] = sample * makeup
            continue
        compressed = thr + (mag - thr) / ratio
        gain = compressed / max(mag, 1e-12)
        out[i] = sample * gain * makeup
    return out.astype(np.float32)
