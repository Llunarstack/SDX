"""Genesis wave 494: trim_silence."""

from __future__ import annotations

import numpy as np
from utils.audio.trim_silence import trim_silence


def test_trim_silence():
    x = np.array([0.0, 0.0, 1.0, 0.5, 0.0], dtype=np.float32)
    y = trim_silence(x, threshold=0.1)
    assert y.tolist() == [1.0, 0.5]
