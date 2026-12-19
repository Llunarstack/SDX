"""Apply a rectangular (boxcar) window — identity, for API symmetry."""

from __future__ import annotations

import numpy as np


def rect_window(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float32).copy()
