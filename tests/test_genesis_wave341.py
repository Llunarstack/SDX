"""Genesis wave 341: allpass."""

from __future__ import annotations

import numpy as np
from utils.audio.allpass import allpass
from utils.audio.impulse import impulse


def test_allpass():
    x = impulse(n=64, index=0, amp=1.0)
    y = allpass(x, coeff=0.5)
    assert y.shape == x.shape
    assert abs(float(np.sum(y * y) - np.sum(x * x))) < 0.15  # energy roughly preserved
