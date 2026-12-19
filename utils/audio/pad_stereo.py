"""Zero-pad (2,N) stereo on left/right time edges."""

from __future__ import annotations

import numpy as np


def pad_stereo(x: np.ndarray, *, left: int = 0, right: int = 0) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    if a.ndim != 2 or a.shape[0] != 2:
        raise ValueError("expected (2, N) stereo")
    return np.pad(a, ((0, 0), (max(0, int(left)), max(0, int(right)))), mode="constant")
