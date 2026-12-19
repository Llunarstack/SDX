"""Ones with same shape as input (float32)."""

from __future__ import annotations

import numpy as np


def ones_like_audio(x: np.ndarray) -> np.ndarray:
    return np.ones_like(np.asarray(x, dtype=np.float32))
