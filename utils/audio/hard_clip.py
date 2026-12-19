"""Hard-clip float audio to a peak threshold."""

from __future__ import annotations

import numpy as np


def hard_clip(x: np.ndarray, *, peak: float = 1.0) -> np.ndarray:
    return np.clip(np.asarray(x, dtype=np.float32), -float(peak), float(peak)).astype(np.float32)
