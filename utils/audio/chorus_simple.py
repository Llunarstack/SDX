"""Simple chorus: dry + delayed modulated copy."""

from __future__ import annotations

import numpy as np

from utils.audio.vibrato import vibrato


def chorus_simple(
    x: np.ndarray,
    rate: float = 1.5,
    depth: float = 0.003,
    mix: float = 0.5,
    sr: float = 44100.0,
) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    wet = vibrato(a, rate=rate, depth=depth, sr=sr)
    m = float(np.clip(mix, 0.0, 1.0))
    return ((1.0 - m) * a + m * wet).astype(np.float32)
