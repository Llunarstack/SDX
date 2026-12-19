"""Sample count for mono or stereo arrays."""

from __future__ import annotations

import numpy as np


def sample_count(x: np.ndarray) -> int:
    a = np.asarray(x)
    if a.ndim == 1:
        return int(a.shape[0])
    if a.ndim == 2 and a.shape[0] == 2:
        return int(a.shape[1])
    if a.ndim == 2 and a.shape[1] == 2:
        return int(a.shape[0])
    return int(a.size)
