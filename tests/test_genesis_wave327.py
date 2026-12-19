"""Genesis wave 327: vibrato."""

from __future__ import annotations

import numpy as np
from utils.audio.sine_tone import sine_tone
from utils.audio.vibrato import vibrato


def test_vibrato():
    x = sine_tone(1600, freq=440, sr=8000, amp=0.5)
    y = vibrato(x, rate=5.0, depth=0.002, sr=8000)
    assert y.shape == x.shape
    assert not np.allclose(x, y)
