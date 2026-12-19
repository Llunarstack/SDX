"""Genesis wave 282: rectify."""

from __future__ import annotations

import numpy as np
from utils.audio.rectify import rectify


def test_rectify():
    x = np.array([-0.5, 0.25], dtype=np.float32)
    y = rectify(x)
    assert float(y[0]) == 0.5 and float(y[1]) == 0.25
