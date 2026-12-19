"""Genesis wave 636: trim_stereo."""

from __future__ import annotations

import numpy as np
from utils.audio.trim_stereo import trim_stereo


def test_trim_stereo():
    x = np.arange(10, dtype=np.float32).reshape(2, 5)
    y = trim_stereo(x, 1, 4)
    assert y.shape == (2, 3)
