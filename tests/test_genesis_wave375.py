"""Genesis wave 375: bypass."""

from __future__ import annotations

import numpy as np
from utils.audio.bypass import bypass


def test_bypass():
    x = np.array([1.0, 2.0], dtype=np.float32)
    y = bypass(x)
    assert np.allclose(x, y) and y is not x
