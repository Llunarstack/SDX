"""Softer cubic: x*(1+|x|^2)/(1+|x|^2*gain) style soft."""

from __future__ import annotations

import numpy as np


def waveshape_cubic_soft(x: np.ndarray, gain: float = 1.0) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    g = max(float(gain), 0.0)
    ax2 = a * a
    return (a * (1.0 + ax2) / (1.0 + ax2 * (1.0 + g))).astype(np.float32)
