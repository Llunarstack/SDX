"""asinh soft saturator."""

from __future__ import annotations

import numpy as np


def waveshape_asinh(x: np.ndarray, drive: float = 1.0) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    d = max(float(drive), 1e-12)
    return np.arcsinh(a * d).astype(np.float32)
