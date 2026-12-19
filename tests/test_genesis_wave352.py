"""Genesis wave 352: compressor."""

from __future__ import annotations

import numpy as np
from utils.audio.compressor import compressor


def test_compressor():
    x = np.array([0.2, 0.9], dtype=np.float32)
    y = compressor(x, threshold=0.5, ratio=4.0, makeup=1.0)
    assert abs(float(y[0]) - 0.2) < 1e-5
    assert float(y[1]) < 0.9
