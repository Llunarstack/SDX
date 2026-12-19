"""Return shape tuple of audio array."""

from __future__ import annotations

import numpy as np


def shape_of(x: np.ndarray) -> tuple[int, ...]:
    return tuple(int(d) for d in np.asarray(x).shape)
