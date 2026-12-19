"""Boolean mask of finite samples."""

from __future__ import annotations

import numpy as np


def finite_mask(x: np.ndarray) -> np.ndarray:
    return np.isfinite(np.asarray(x, dtype=np.float32))
