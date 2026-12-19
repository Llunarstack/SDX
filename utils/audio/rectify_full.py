"""Full-wave rectify mono (|x|)."""

from __future__ import annotations

import numpy as np


def rectify_full(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    return np.abs(a).astype(np.float32)
