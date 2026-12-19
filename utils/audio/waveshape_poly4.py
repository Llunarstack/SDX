"""Polynomial soft clip: x - x^3/3 + x^5/5 truncated."""

from __future__ import annotations

import numpy as np


def waveshape_poly4(x: np.ndarray) -> np.ndarray:
    a = np.clip(np.asarray(x, dtype=np.float32).reshape(-1), -1.0, 1.0)
    return (a - (a**3) / 3.0 + (a**5) / 5.0).astype(np.float32)
