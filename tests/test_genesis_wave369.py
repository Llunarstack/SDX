"""Genesis wave 369: wet/dry."""

from __future__ import annotations

import numpy as np
from utils.audio.wet_dry import wet_dry


def test_wet_dry():
    d = np.zeros(8, dtype=np.float32)
    w = np.ones(8, dtype=np.float32)
    assert abs(float(wet_dry(d, w, mix=0.5)[0]) - 0.5) < 1e-5
