"""Simple flanger: dry + short delayed modulated copy."""

from __future__ import annotations

import numpy as np

from utils.audio.vibrato import vibrato


def flanger_simple(
    x: np.ndarray,
    rate: float = 0.5,
    depth: float = 0.002,
    feedback: float = 0.3,
    mix: float = 0.5,
    sr: float = 44100.0,
) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    wet = vibrato(a, rate=rate, depth=depth, sr=sr)
    fb = float(np.clip(feedback, 0.0, 0.95))
    wet = (wet + fb * np.roll(wet, 1)).astype(np.float32)
    m = float(np.clip(mix, 0.0, 1.0))
    return ((1.0 - m) * a + m * wet).astype(np.float32)
