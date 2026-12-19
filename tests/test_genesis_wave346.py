"""Genesis wave 346: flanger."""

from __future__ import annotations

import numpy as np
from utils.audio.flanger import flanger
from utils.audio.sine_tone import sine_tone


def test_flanger():
    x = sine_tone(1200, freq=440, sr=8000, amp=0.4)
    y = flanger(x, sr=8000, mix=0.5)
    assert y.shape == x.shape
    assert not np.allclose(x, y)
