"""True if array looks like (2, N) stereo."""

from __future__ import annotations

import numpy as np


def is_stereo(x: np.ndarray) -> bool:
    a = np.asarray(x)
    return a.ndim == 2 and a.shape[0] == 2
