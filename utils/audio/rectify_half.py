"""Half-wave rectify: negative samples → 0."""

from __future__ import annotations

import numpy as np


def rectify_half(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    return np.maximum(a, 0.0).astype(np.float32)
