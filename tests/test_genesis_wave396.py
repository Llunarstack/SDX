"""Genesis wave 396: copy_audio."""

from __future__ import annotations

import numpy as np
from utils.audio.copy_audio import copy_audio


def test_copy_audio():
    x = np.array([1.0, 2.0], dtype=np.float32)
    y = copy_audio(x)
    y[0] = 0
    assert float(x[0]) == 1.0
