"""Genesis wave 324: tremolo."""

from __future__ import annotations

import numpy as np
from utils.audio.tremolo import tremolo


def test_tremolo():
    x = np.ones(8000, dtype=np.float32)
    y = tremolo(x, sr=8000, rate_hz=2.0, depth=0.5)
    assert y.min() < y.max()
