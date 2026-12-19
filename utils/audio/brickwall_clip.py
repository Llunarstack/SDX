"""Hard brickwall clip at a peak threshold."""

from __future__ import annotations

import numpy as np


def brickwall_clip(x: np.ndarray, *, threshold: float = 1.0) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    t = abs(float(threshold))
    return np.clip(a, -t, t).astype(np.float32)
