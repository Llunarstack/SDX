"""Return numpy dtype name for an array."""

from __future__ import annotations

import numpy as np


def dtype_name(x: np.ndarray) -> str:
    return str(np.asarray(x).dtype)
