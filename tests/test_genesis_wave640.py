"""Genesis wave 640: pad_stereo."""

from __future__ import annotations

import numpy as np
from utils.audio.pad_stereo import pad_stereo


def test_pad_stereo():
    x = np.ones((2, 2), dtype=np.float32)
    y = pad_stereo(x, left=1, right=1)
    assert y.shape == (2, 4)
    assert float(y[0, 0]) == 0.0
