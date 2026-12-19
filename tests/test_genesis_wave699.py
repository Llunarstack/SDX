"""Genesis wave 699: ensure_mono."""

from __future__ import annotations

import numpy as np
from utils.audio.ensure_mono import ensure_mono


def test_ensure_mono():
    assert ensure_mono(np.ones(3)).shape == (3,)
    y = ensure_mono(np.array([[1.0, 3.0], [5.0, 7.0]], dtype=np.float32))
    assert abs(float(y[0]) - 3.0) < 1e-5
