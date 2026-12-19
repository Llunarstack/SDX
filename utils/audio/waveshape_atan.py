"""atan soft saturator normalized by 2/pi."""

from __future__ import annotations

import math

import numpy as np


def waveshape_atan(x: np.ndarray, drive: float = 1.0) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    d = max(float(drive), 1e-12)
    return ((2.0 / math.pi) * np.arctan(a * d)).astype(np.float32)
