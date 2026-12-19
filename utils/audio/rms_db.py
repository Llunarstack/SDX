"""RMS level in dBFS for mono/stereo float audio."""

from __future__ import annotations

import numpy as np


def rms_dbfs(x: np.ndarray, *, eps: float = 1e-12) -> float:
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    if a.size == 0:
        return float("-inf")
    rms = float(np.sqrt(np.mean(a * a) + eps))
    return float(20.0 * np.log10(max(rms, eps)))
