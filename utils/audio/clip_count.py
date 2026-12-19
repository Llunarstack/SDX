"""Count samples at or above a clip threshold."""

from __future__ import annotations

import numpy as np


def clip_count(x: np.ndarray, *, threshold: float = 1.0) -> int:
    a = np.asarray(x, dtype=np.float32)
    return int(np.sum(np.abs(a) >= float(threshold)))
