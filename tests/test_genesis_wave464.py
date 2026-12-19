"""Genesis wave 464: atan_softclip."""

from __future__ import annotations

import numpy as np
from utils.audio.atan_softclip import atan_softclip


def test_atan_softclip():
    y = atan_softclip(np.array([0.0, 10.0], dtype=np.float32), drive=2.0)
    assert abs(float(y[0])) < 1e-6
    assert abs(float(y[1])) <= 1.0 + 1e-5
