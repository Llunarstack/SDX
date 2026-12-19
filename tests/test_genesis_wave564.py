"""Genesis wave 564: brickwall_clip."""

from __future__ import annotations

import numpy as np
from utils.audio.brickwall_clip import brickwall_clip


def test_brickwall_clip():
    x = np.array([1.5, -2.0, 0.5], dtype=np.float32)
    y = brickwall_clip(x, threshold=1.0)
    assert y.tolist() == [1.0, -1.0, 0.5]
