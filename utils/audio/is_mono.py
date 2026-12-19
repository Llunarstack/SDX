"""True if array looks like mono 1D."""

from __future__ import annotations

import numpy as np


def is_mono(x: np.ndarray) -> bool:
    return np.asarray(x).ndim == 1
