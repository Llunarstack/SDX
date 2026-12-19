"""Genesis wave 684: copy_stereo."""

from __future__ import annotations

import numpy as np
from utils.audio.copy_stereo import copy_stereo


def test_copy_stereo():
    x = np.ones((2, 3), dtype=np.float32)
    y = copy_stereo(x)
    assert y is not x
    assert y.tolist() == x.tolist()
