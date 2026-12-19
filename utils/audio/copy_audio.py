"""Deep copy a float audio buffer."""

from __future__ import annotations

import numpy as np


def copy_audio(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float32).copy()
