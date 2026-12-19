"""Hard clip waveshaper."""

from __future__ import annotations

import numpy as np

from utils.audio.limiter_simple import limiter_simple


def waveshape_hard(x: np.ndarray, ceiling: float = 1.0) -> np.ndarray:
    return limiter_simple(x, ceiling=ceiling)
