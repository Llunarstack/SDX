"""Genesis wave 262: bitcrush."""

from __future__ import annotations

import numpy as np
from utils.audio.bitcrush import bitcrush


def test_bitcrush():
    x = np.linspace(-1, 1, 64, dtype=np.float32)
    y = bitcrush(x, bits=4, hold=2)
    assert y.shape == x.shape
    assert float(np.max(np.abs(y))) <= 1.0 + 1e-5
