"""Concatenate mono buffers."""

from __future__ import annotations

import numpy as np


def concat_mono(*parts: np.ndarray) -> np.ndarray:
    arrays = [np.asarray(p, dtype=np.float32).reshape(-1) for p in parts]
    if not arrays:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(arrays)
