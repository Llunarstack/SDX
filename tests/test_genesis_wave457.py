"""Genesis wave 457: zero_pad."""

from __future__ import annotations

import numpy as np
from utils.audio.zero_pad import zero_pad


def test_zero_pad():
    y = zero_pad(np.array([1.0, 2.0]), left=1, right=2)
    assert y.tolist() == [0.0, 1.0, 2.0, 0.0, 0.0]
