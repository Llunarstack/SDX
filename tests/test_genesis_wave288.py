"""Genesis wave 288: triangle wave."""

from __future__ import annotations

import numpy as np
from utils.audio.triangle_wave import triangle_wave


def test_triangle_wave():
    x = triangle_wave(hz=5, sr=1000, seconds=1.0, amp=1.0)
    assert len(x) == 1000
    assert float(np.max(x)) <= 1.0 + 1e-5
