"""Indices where |x| >= threshold."""

from __future__ import annotations

import numpy as np


def where_clip(x: np.ndarray, *, threshold: float = 1.0) -> list[int]:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    return [int(i) for i in np.flatnonzero(np.abs(a) >= float(threshold))]
