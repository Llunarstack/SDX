"""Genesis wave 330: chorus."""

from __future__ import annotations

import numpy as np
from utils.audio.chorus import chorus
from utils.audio.sine_tone import sine_tone


def test_chorus():
    x = sine_tone(hz=220, sr=8000, seconds=0.25, amp=0.4)
    y = chorus(x, sr=8000, mix=0.5)
    assert y.shape == x.shape
    assert not np.allclose(x, y)
