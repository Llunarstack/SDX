"""Genesis wave 206: stereo interleave."""

from __future__ import annotations

import numpy as np
from utils.audio.interleave import deinterleave, interleave


def test_interleave():
    l = np.arange(4, dtype=np.float32)
    r = np.arange(4, dtype=np.float32) + 10
    x = interleave(l, r)
    assert x.shape == (4, 2)
    a, b = deinterleave(x)
    assert np.allclose(a, l) and np.allclose(b, r)
