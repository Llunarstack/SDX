"""Genesis wave 259: fade_in/out."""

from __future__ import annotations

import numpy as np
from utils.audio.fade_io import fade_in, fade_out


def test_fade_io():
    x = np.ones(100, dtype=np.float32)
    assert float(fade_in(x, samples=10)[0]) == 0.0
    assert float(fade_out(x, samples=10)[-1]) == 0.0
