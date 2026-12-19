"""Genesis wave 644: fade_stereo."""

from __future__ import annotations

import numpy as np
from utils.audio.fade_stereo import fade_stereo


def test_fade_stereo():
    x = np.ones((2, 10), dtype=np.float32)
    y = fade_stereo(x, fade_in=3, fade_out=3)
    assert float(y[0, 0]) == 0.0
    assert float(y[0, -1]) == 0.0
