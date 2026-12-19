"""Genesis wave 803: double / half / argmax / argmin."""

from __future__ import annotations

import numpy as np
from utils.audio.argmax_signal import argmax_signal
from utils.audio.argmin_signal import argmin_signal
from utils.world.double import double
from utils.world.half import half


def test_wave803():
    assert double(3) == 6.0 and half(8) == 4.0
    x = np.array([1.0, 5.0, -2.0], dtype=np.float32)
    assert argmax_signal(x) == 1
    assert argmin_signal(x) == 2
