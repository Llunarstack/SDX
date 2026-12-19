"""Genesis wave 290: saw wave."""

from __future__ import annotations

import numpy as np
from utils.audio.saw_wave import saw_wave


def test_saw_wave():
    x = saw_wave(hz=2, sr=100, seconds=1.0, amp=1.0)
    assert len(x) == 100
    assert float(np.min(x)) >= -1.0 - 1e-5
