"""Generate mono cosine tone."""

from __future__ import annotations

import numpy as np


def cosine_tone(n: int, freq: float = 440.0, sr: float = 44100.0, amp: float = 1.0) -> np.ndarray:
    length = max(0, int(n))
    if length == 0:
        return np.zeros(0, dtype=np.float32)
    t = np.arange(length, dtype=np.float32) / float(sr)
    return (float(amp) * np.cos(2.0 * np.pi * float(freq) * t)).astype(np.float32)
