"""Normalize waveform to a target RMS level (linear, not dB)."""

from __future__ import annotations

import numpy as np

from utils.audio.rms import rms


def rms_normalize(x: np.ndarray, *, target: float = 0.1, eps: float = 1e-12) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    level = max(rms(a), eps)
    return (a * (float(target) / level)).astype(np.float32)
