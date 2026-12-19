"""Generate a sawtooth wave fixture."""

from __future__ import annotations

import numpy as np


def saw_wave(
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
    saw = 2.0 * phase - 1.0
    return (amp * saw).astype(np.float32)
