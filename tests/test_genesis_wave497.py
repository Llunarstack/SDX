"""Genesis wave 497: pitch_shift_naive."""

from __future__ import annotations

import numpy as np
from utils.audio.pitch_shift_naive import pitch_shift_naive


def test_pitch_shift_naive():
    x = np.sin(np.linspace(0, 40, 2000, dtype=np.float32))
    y = pitch_shift_naive(x, semitones=2.0)
    assert y.shape == x.shape
