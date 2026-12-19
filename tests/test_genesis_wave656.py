"""Genesis wave 656: dc_block_stereo."""

from __future__ import annotations

import numpy as np
from utils.audio.dc_block_stereo import dc_block_stereo


def test_dc_block_stereo():
    x = np.ones((2, 64), dtype=np.float32) * 0.5
    y = dc_block_stereo(x, r=0.9)
    assert y.shape == (2, 64)
    assert np.isfinite(y).all()
    assert abs(float(y[0, -1])) < abs(float(y[0, 1]))
