"""Amplitude modulate carrier by modulator in [0,1]-ish."""

from __future__ import annotations

import numpy as np


def am_modulate(carrier: np.ndarray, modulator: np.ndarray, depth: float = 1.0) -> np.ndarray:
    c = np.asarray(carrier, dtype=np.float32).reshape(-1)
    m = np.asarray(modulator, dtype=np.float32).reshape(-1)
    n = min(c.size, m.size)
    d = float(np.clip(depth, 0.0, 1.0))
    # map modulator roughly to [0,1] via abs then scale
    mod = np.clip(np.abs(m[:n]), 0.0, 1.0)
    gain = (1.0 - d) + d * mod
    return (c[:n] * gain).astype(np.float32)
