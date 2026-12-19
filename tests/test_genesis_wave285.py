"""Genesis wave 285: square wave."""

from __future__ import annotations

import numpy as np
from utils.audio.square_wave import square_wave


def test_square_wave():
    x = square_wave(hz=10, sr=1000, seconds=1.0, amp=0.5)
    assert len(x) == 1000
    assert abs(float(np.max(np.abs(x))) - 0.5) < 1e-5
