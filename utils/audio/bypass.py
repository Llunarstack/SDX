"""No-op FX for chain placeholders."""

from __future__ import annotations

import numpy as np


def bypass(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float32).copy()
