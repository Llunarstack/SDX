"""Simple phaser: dry + allpass cascade feedback."""

from __future__ import annotations

import numpy as np

from utils.audio.allpass import allpass


def phaser(
    x: np.ndarray,
    *,
    stages: int = 4,
    coeff: float = 0.7,
    mix: float = 0.5,
) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    wet = a.copy()
    for _ in range(max(1, stages)):
        wet = allpass(wet, coeff=coeff)
    mix = float(min(1.0, max(0.0, mix)))
    return ((1.0 - mix) * a + mix * wet).astype(np.float32)
