"""Constant-power pan mono → stereo (2, N)."""

from __future__ import annotations

import math

import numpy as np


def pan_stereo(x: np.ndarray, *, pan: float = 0.0) -> np.ndarray:
    """pan in [-1,1] left→right."""
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    p = float(min(1.0, max(-1.0, pan)))
    # Map [-1,1] → [0,1] for equal-power
    t = 0.5 * (p + 1.0)
    left = math.cos(t * math.pi * 0.5)
    right = math.sin(t * math.pi * 0.5)
    return np.stack([a * left, a * right], axis=0).astype(np.float32)
