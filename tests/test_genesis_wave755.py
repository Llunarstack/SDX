"""Genesis wave 755: finite_mask."""

from __future__ import annotations

import numpy as np
from utils.audio.finite_mask import finite_mask


def test_finite_mask():
    x = np.array([1.0, np.nan], dtype=np.float32)
    m = finite_mask(x)
    assert m.tolist() == [True, False]
