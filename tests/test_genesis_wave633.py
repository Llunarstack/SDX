"""Genesis wave 633: concat_stereo."""

from __future__ import annotations

import numpy as np
from utils.audio.concat_stereo import concat_stereo


def test_concat_stereo():
    a = np.ones((2, 3), dtype=np.float32)
    b = np.zeros((2, 2), dtype=np.float32)
    y = concat_stereo(a, b)
    assert y.shape == (2, 5)
