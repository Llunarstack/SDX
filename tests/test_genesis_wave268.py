"""Genesis wave 268: DC blocker."""

from __future__ import annotations

import numpy as np
from utils.audio.dc_block import dc_block


def test_dc_block():
    x = np.ones(2000, dtype=np.float32) * 0.5
    y = dc_block(x)
    assert abs(float(y.mean())) < abs(float(x.mean()))
    assert abs(float(y[-1])) < 0.05
