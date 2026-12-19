"""Tremolo: amplitude LFO on mono."""

from __future__ import annotations

import numpy as np


def tremolo(x: np.ndarray, rate: float = 5.0, depth: float = 0.5, sr: float = 44100.0) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    if a.size == 0:
        return a.copy()
    t = np.arange(a.size, dtype=np.float32) / float(sr)
    d = float(np.clip(depth, 0.0, 1.0))
    lfo = 0.5 * (1.0 + np.sin(2.0 * np.pi * float(rate) * t))
    gain = (1.0 - d) + d * lfo
    return (a * gain).astype(np.float32)
