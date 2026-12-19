"""Create a mono zero buffer of length n."""

from __future__ import annotations

import numpy as np


def zeros(n: int) -> np.ndarray:
    return np.zeros(max(0, int(n)), dtype=np.float32)
