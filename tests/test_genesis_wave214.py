"""Genesis wave 214: sine tone fixture."""

from __future__ import annotations

import numpy as np
from utils.audio.sine_tone import sine_tone


def test_sine_tone():
    x = sine_tone(hz=440.0, sr=8000, seconds=0.5, amp=0.5)
    assert len(x) == 4000
    assert abs(float(np.max(np.abs(x))) - 0.5) < 1e-3
