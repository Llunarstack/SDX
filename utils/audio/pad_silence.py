"""Pad mono with leading/trailing silence."""

from __future__ import annotations

import numpy as np


def pad_silence(x: np.ndarray, lead: int = 0, trail: int = 0) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    left = max(0, int(lead))
    right = max(0, int(trail))
    return np.concatenate(
        [
            np.zeros(left, dtype=np.float32),
            a,
            np.zeros(right, dtype=np.float32),
        ]
    )
