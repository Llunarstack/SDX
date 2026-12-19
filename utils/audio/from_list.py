"""Build float32 mono from a Python list."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def from_list(values: Sequence[float]) -> np.ndarray:
    return np.asarray(list(values), dtype=np.float32)
