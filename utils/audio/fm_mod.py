"""Simple FM: integrate (carrier_hz + depth * modulator) phase."""

from __future__ import annotations

import numpy as np


def fm_mod(
    modulator: np.ndarray,
    *,
    sr: int = 22050,
    carrier_hz: float = 440.0,
    depth_hz: float = 50.0,
    amp: float = 0.5,
) -> np.ndarray:
    m = np.asarray(modulator, dtype=np.float64).reshape(-1)
    if sr <= 0:
        raise ValueError("sr must be positive")
    inst = carrier_hz + depth_hz * m
    phase = np.cumsum(2.0 * np.pi * inst / sr)
    return (amp * np.sin(phase)).astype(np.float32)
