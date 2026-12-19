"""Genesis wave 387: balance."""

from __future__ import annotations

import numpy as np
from utils.audio.balance import balance


def test_balance():
    st = np.ones((2, 8), dtype=np.float32)
    left = balance(st, amount=-1.0)
    assert float(left[0].mean()) > float(left[1].mean())
