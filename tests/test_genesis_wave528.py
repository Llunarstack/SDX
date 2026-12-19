"""Genesis wave 528: stereo_flip."""

from __future__ import annotations

import numpy as np
from utils.audio.stereo_flip import stereo_flip


def test_stereo_flip():
    x = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    y = stereo_flip(x)
    assert y.tolist() == [[3.0, 4.0], [1.0, 2.0]]
