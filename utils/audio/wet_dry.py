"""Wet/dry mix helper for FX chains."""

from __future__ import annotations

import numpy as np


def wet_dry(dry: np.ndarray, wet: np.ndarray, *, mix: float = 0.5) -> np.ndarray:
    d = np.asarray(dry, dtype=np.float32).reshape(-1)
    w = np.asarray(wet, dtype=np.float32).reshape(-1)
    n = min(len(d), len(w))
    mix = float(min(1.0, max(0.0, mix)))
    return ((1.0 - mix) * d[:n] + mix * w[:n]).astype(np.float32)
