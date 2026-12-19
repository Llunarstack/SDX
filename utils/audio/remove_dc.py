"""Subtract mean DC from mono signal."""

from __future__ import annotations

import numpy as np

from utils.audio.dc_offset import dc_offset


def remove_dc(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    if a.size == 0:
        return a.copy()
    return (a - dc_offset(a)).astype(np.float32)
