"""Convert mono buffer to Python list of floats."""

from __future__ import annotations

import numpy as np


def to_list(x: np.ndarray) -> list[float]:
    return [float(v) for v in np.asarray(x, dtype=np.float32).reshape(-1)]
