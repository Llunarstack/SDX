"""Genesis wave 327: vibrato."""

from __future__ import annotations

import numpy as np
from utils.audio.sine_tone import sine_tone
from utils.audio.vibrato import vibrato


def test_vibrato():
    x = sine_tone(hz=440, sr=8000, seconds=0.2, amp=0.5)
    y = vibrato(x, sr=8000, rate_hz=5.0, depth_ms=2.0)
    assert y.shape == x.shape
    assert not np.allclose(x, y)
