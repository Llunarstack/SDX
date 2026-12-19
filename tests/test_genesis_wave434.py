"""Genesis wave 434: lowshelf."""

from __future__ import annotations

import numpy as np
from utils.audio.lowshelf import lowshelf


def test_lowshelf():
    x = np.sin(np.linspace(0, 4, 100, dtype=np.float32))
    y = lowshelf(x, gain_db=-3.0)
    assert y.shape == x.shape
    assert np.isfinite(y).all()
