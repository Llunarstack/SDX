"""Time-reverse a mono buffer."""

from __future__ import annotations

import numpy as np


def reverse_audio(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float32).reshape(-1)[::-1].copy()
