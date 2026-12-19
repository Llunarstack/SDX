"""Convert interleaved LRLR... to (2,N)."""

from __future__ import annotations

import numpy as np


def deinterleave_stereo(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    if a.size % 2:
        raise ValueError("interleaved length must be even")
    return a.reshape(-1, 2).T.copy()
