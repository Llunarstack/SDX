"""Pan mono into stereo: -1 left, +1 right (constant power)."""

from __future__ import annotations

import math

import numpy as np


def pan_mono(x: np.ndarray, pan: float = 0.0) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    p = float(np.clip(pan, -1.0, 1.0))
    angle = (p + 1.0) * 0.25 * math.pi
    left = math.cos(angle)
    right = math.sin(angle)
    out = np.empty((a.size, 2), dtype=np.float32)
    out[:, 0] = a * left
    out[:, 1] = a * right
    return out
