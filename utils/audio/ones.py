"""Create a mono ones buffer of length n."""

from __future__ import annotations

import numpy as np


def ones(n: int) -> np.ndarray:
    return np.ones(max(0, int(n)), dtype=np.float32)
