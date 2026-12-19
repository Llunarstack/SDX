"""Flanger: short modulated delay mixed with dry."""

from __future__ import annotations

import numpy as np

from utils.audio.vibrato import vibrato


def flanger(
    x: np.ndarray,
    *,
    sr: int = 22050,
    rate_hz: float = 0.25,
    depth_ms: float = 5.0,
    mix: float = 0.5,
    feedback: float = 0.3,
) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    wet = vibrato(a, rate=rate_hz, depth=depth_ms / 1000.0, sr=sr)
    # simple feedback blend
    wet = (wet + feedback * np.roll(wet, max(1, int(0.001 * sr)))).astype(np.float32)
    mix = float(min(1.0, max(0.0, mix)))
    return ((1.0 - mix) * a + mix * wet).astype(np.float32)
