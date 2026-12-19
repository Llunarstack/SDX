"""Genesis wave 451: deemphasis."""

from __future__ import annotations

import numpy as np
from utils.audio.deemphasis import deemphasis
from utils.audio.preemphasis import preemphasis


def test_deemphasis_roundtrip():
    x = np.sin(np.linspace(0, 8, 64, dtype=np.float32))
    y = deemphasis(preemphasis(x, coef=0.9), coef=0.9)
    assert np.allclose(x, y, atol=1e-4)
