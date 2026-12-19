"""Genesis wave 672: reverse_stereo."""

from __future__ import annotations

import numpy as np
from utils.audio.reverse_stereo import reverse_stereo


def test_reverse_stereo():
    x = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    y = reverse_stereo(x)
    assert y[0].tolist() == [3.0, 2.0, 1.0]
