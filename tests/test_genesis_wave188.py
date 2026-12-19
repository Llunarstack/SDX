"""Genesis wave 188: audio crossfade."""

from __future__ import annotations

import numpy as np
from utils.audio.crossfade_audio import crossfade


def test_crossfade():
    a = np.ones(500, dtype=np.float32)
    b = np.ones(500, dtype=np.float32) * 0.5
    y = crossfade(a, b, fade=64)
    assert len(y) == 500 + 500 - 64
    assert 0.4 < float(y[500]) < 0.9
