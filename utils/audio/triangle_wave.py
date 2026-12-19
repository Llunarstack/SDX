"""Generate a triangle wave fixture."""

from __future__ import annotations

import numpy as np


def triangle_wave(
    *,
    hz: float = 440.0,
    sr: int = 22050,
    seconds: float = 1.0,
    amp: float = 0.5,
) -> np.ndarray:
    if sr <= 0 or seconds < 0:
        raise ValueError("invalid sr/seconds")
    n = int(round(seconds * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    phase = (t * hz) % 1.0
    tri = 2.0 * np.abs(2.0 * phase - 1.0) - 1.0
    return (amp * tri).astype(np.float32)
