"""Full-wave rectify a waveform (absolute value)."""

from __future__ import annotations

import numpy as np


def rectify(x: np.ndarray) -> np.ndarray:
    return np.abs(np.asarray(x, dtype=np.float32)).astype(np.float32)
