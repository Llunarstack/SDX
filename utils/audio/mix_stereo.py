"""Mix two (2,N) stereo buses with gains."""

from __future__ import annotations

import numpy as np


def mix_stereo(
    a: np.ndarray,
    b: np.ndarray,
    *,
    gain_a: float = 1.0,
    gain_b: float = 1.0,
) -> np.ndarray:
    aa = np.asarray(a, dtype=np.float32)
    bb = np.asarray(b, dtype=np.float32)
    if aa.ndim != 2 or aa.shape[0] != 2 or bb.ndim != 2 or bb.shape[0] != 2:
        raise ValueError("expected (2, N) stereo inputs")
    n = max(aa.shape[1], bb.shape[1])
    out = np.zeros((2, n), dtype=np.float32)
    out[:, : aa.shape[1]] += aa * float(gain_a)
    out[:, : bb.shape[1]] += bb * float(gain_b)
    return out
