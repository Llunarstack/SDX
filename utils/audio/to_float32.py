"""Cast audio array to float32 copy."""

from __future__ import annotations

import numpy as np


def to_float32(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float32).copy()
