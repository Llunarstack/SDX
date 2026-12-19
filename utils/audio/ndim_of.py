"""Return number of dimensions of audio array."""

from __future__ import annotations

import numpy as np


def ndim_of(x: np.ndarray) -> int:
    return int(np.asarray(x).ndim)
