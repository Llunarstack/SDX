"""Peak / RMS normalize mono or channel-first audio."""

from __future__ import annotations

import numpy as np


def peak_normalize(x: np.ndarray, *, peak: float = 0.99) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    m = float(np.max(np.abs(a))) if a.size else 0.0
    if m < 1e-12:
        return a.copy()
    return (a * (float(peak) / m)).astype(np.float32)


def rms_normalize(x: np.ndarray, *, target_rms: float = 0.1) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    rms = float(np.sqrt(np.mean(a * a) + 1e-12)) if a.size else 0.0
    if rms < 1e-12:
        return a.copy()
    return (a * (float(target_rms) / rms)).astype(np.float32)
