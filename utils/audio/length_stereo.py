"""Return sample count of (2,N) stereo."""

from __future__ import annotations

import numpy as np


def length_stereo(x: np.ndarray) -> int:
    a = np.asarray(x)
    if a.ndim != 2 or a.shape[0] != 2:
        raise ValueError("expected (2, N) stereo")
    return int(a.shape[1])
