"""Genesis wave 343: phaser."""

from __future__ import annotations

import numpy as np
from utils.audio.phaser import phaser
from utils.audio.sine_tone import sine_tone


def test_phaser():
    x = sine_tone(800, freq=440, sr=8000, amp=0.5)
    y = phaser(x, stages=3, mix=0.5)
    assert y.shape == x.shape
    assert not np.allclose(x, y)
