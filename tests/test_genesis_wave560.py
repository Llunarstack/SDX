"""Genesis wave 560: fade_cosine."""

from __future__ import annotations

import numpy as np
from utils.audio.fade_cosine import fade_cosine


def test_fade_cosine():
    x = np.ones(20, dtype=np.float32)
    y = fade_cosine(x, fade_in=5, fade_out=5)
    assert abs(float(y[0])) < 1e-5
    assert abs(float(y[-1])) < 1e-5
    assert abs(float(y[10]) - 1.0) < 1e-5
