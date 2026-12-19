"""Remove mean DC offset from a waveform."""

from __future__ import annotations

import numpy as np


def dc_offset_remove(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    return (a - float(np.mean(a))).astype(np.float32)
