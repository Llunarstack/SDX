"""Genesis wave 158: linear audio resample."""

from __future__ import annotations

import numpy as np
from utils.audio.resample_linear import resample_linear


def test_resample_linear_length():
    x = np.sin(np.linspace(0, 2 * np.pi, 1000, dtype=np.float32))
    y = resample_linear(x, src_sr=1000, dst_sr=500)
    assert 490 <= len(y) <= 510
    z = resample_linear(x, src_sr=1000, dst_sr=1000)
    assert len(z) == len(x)
