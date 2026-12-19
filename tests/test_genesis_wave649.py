"""Genesis wave 649: invert_stereo."""

from __future__ import annotations

import numpy as np
from utils.audio.invert_stereo import invert_stereo


def test_invert_stereo():
    x = np.array([[1.0, -0.5], [0.25, 0.0]], dtype=np.float32)
    y = invert_stereo(x)
    assert y.tolist() == [[-1.0, 0.5], [-0.25, 0.0]]
