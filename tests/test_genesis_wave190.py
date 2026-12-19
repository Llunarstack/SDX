"""Genesis wave 190: DC offset removal."""

from __future__ import annotations

import numpy as np
from utils.audio.dc_offset import remove_dc


def test_remove_dc():
    x = np.ones(100, dtype=np.float32) * 0.25
    y = remove_dc(x)
    assert abs(float(y.mean())) < 1e-6
