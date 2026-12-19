"""Soft gate with smooth gain curve below threshold."""

from __future__ import annotations

import numpy as np


def soft_gate(x: np.ndarray, *, threshold: float = 0.05, ratio: float = 4.0) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    thr = max(1e-9, float(threshold))
    r = max(1.0, float(ratio))
    mag = np.abs(a)
    # Below threshold, attenuate toward zero with ratio
    gain = np.ones_like(mag)
    below = mag < thr
    # gain = (mag/thr)^(ratio-1) roughly softens
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.power(np.maximum(mag, 1e-12) / thr, r - 1.0)
    gain = np.where(below, g, 1.0)
    return (a * gain).astype(np.float32)
