"""Genesis wave 621: amplitude_modulate."""

from __future__ import annotations

import numpy as np
from utils.audio.amplitude_modulate import amplitude_modulate


def test_amplitude_modulate():
    c = np.ones(4, dtype=np.float32)
    m = np.array([0.0, 0.5, 1.0, 0.5], dtype=np.float32)
    y = amplitude_modulate(c, m)
    assert y.tolist() == [0.0, 0.5, 1.0, 0.5]
