"""Genesis wave 354: limiter."""

from __future__ import annotations

import numpy as np
from utils.audio.limiter import limiter


def test_limiter():
    x = np.array([0.5, 1.2, -1.5], dtype=np.float32)
    y = limiter(x, ceiling=0.9)
    assert float(np.max(np.abs(y))) <= 0.95 + 1e-3
