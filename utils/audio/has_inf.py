"""True if audio contains Inf."""

from __future__ import annotations

import numpy as np


def has_inf(x: np.ndarray) -> bool:
    return bool(np.isinf(np.asarray(x, dtype=np.float32)).any())
