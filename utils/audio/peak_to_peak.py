"""Peak-to-peak amplitude range."""

from __future__ import annotations

import numpy as np


def peak_to_peak(x: np.ndarray) -> float:
    a = np.asarray(x, dtype=np.float32)
    if a.size == 0:
        return 0.0
    return float(np.max(a) - np.min(a))
