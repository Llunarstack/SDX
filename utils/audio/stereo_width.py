"""Stereo width: 0 mono, 1 original, >1 wider via mid/side."""

from __future__ import annotations

import numpy as np


def stereo_width(x: np.ndarray, width: float = 1.0) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    if a.ndim != 2 or a.shape[1] != 2:
        raise ValueError("expected stereo shape (n, 2)")
    w = max(0.0, float(width))
    mid = 0.5 * (a[:, 0] + a[:, 1])
    side = 0.5 * (a[:, 0] - a[:, 1]) * w
    out = np.empty_like(a)
    out[:, 0] = mid + side
    out[:, 1] = mid - side
    return out
