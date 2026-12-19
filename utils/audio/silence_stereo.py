"""Generate silent (2,N) stereo."""

from __future__ import annotations

import numpy as np


def silence_stereo(n: int) -> np.ndarray:
    return np.zeros((2, max(0, int(n))), dtype=np.float32)
