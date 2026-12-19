"""Convert (2,N) to interleaved (N*2,) LRLR..."""

from __future__ import annotations

import numpy as np


def interleave_stereo(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    if a.ndim != 2 or a.shape[0] != 2:
        raise ValueError("expected (2, N) stereo")
    return np.column_stack([a[0], a[1]]).reshape(-1)
