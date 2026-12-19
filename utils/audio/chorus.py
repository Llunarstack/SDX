"""Simple chorus: dry + delayed vibrato tap."""

from __future__ import annotations

import numpy as np

from utils.audio.vibrato import vibrato


def chorus(
    x: np.ndarray,
    *,
    sr: int = 22050,
    rate_hz: float = 1.5,
    depth_ms: float = 8.0,
    mix: float = 0.5,
) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    wet = vibrato(a, sr=sr, rate_hz=rate_hz, depth_ms=depth_ms)
    mix = float(min(1.0, max(0.0, mix)))
    return ((1.0 - mix) * a + mix * wet).astype(np.float32)
