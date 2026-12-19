"""True if audio contains NaN."""

from __future__ import annotations

import numpy as np


def has_nan(x: np.ndarray) -> bool:
    return bool(np.isnan(np.asarray(x, dtype=np.float32)).any())
