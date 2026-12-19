"""tanh soft clip of mono samples."""

from __future__ import annotations

import numpy as np


def soft_clip(x: np.ndarray, drive: float = 1.0) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    d = max(float(drive), 1e-12)
    return np.tanh(a * d).astype(np.float32)
