"""Apply linear gain to (2,N) stereo."""

from __future__ import annotations

import numpy as np


def gain_stereo(x: np.ndarray, *, gain: float = 1.0) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    if a.ndim != 2 or a.shape[0] != 2:
        raise ValueError("expected (2, N) stereo")
    return (a * float(gain)).astype(np.float32)
