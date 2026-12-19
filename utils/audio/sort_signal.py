"""Return sorted copy of mono samples."""

from __future__ import annotations

import numpy as np


def sort_signal(x: np.ndarray) -> np.ndarray:
    return np.sort(np.asarray(x, dtype=np.float32).reshape(-1))
