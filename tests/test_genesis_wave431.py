"""Genesis wave 431: highshelf."""

from __future__ import annotations

import numpy as np
from utils.audio.highshelf import highshelf


def test_highshelf():
    x = np.sin(np.linspace(0, 20, 200, dtype=np.float32))
    y = highshelf(x, gain_db=3.0)
    assert y.shape == x.shape
    assert np.isfinite(y).all()
