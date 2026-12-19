"""Peak absolute amplitude per channel and global."""

from __future__ import annotations

import numpy as np


def peak_stereo(x: np.ndarray) -> tuple[float, float, float]:
    a = np.asarray(x, dtype=np.float32)
    if a.ndim != 2 or a.shape[0] != 2:
        raise ValueError("expected (2, N) stereo")
    lp = float(np.max(np.abs(a[0]))) if a.shape[1] else 0.0
    rp = float(np.max(np.abs(a[1]))) if a.shape[1] else 0.0
    return lp, rp, max(lp, rp)
