"""Genesis wave 276: invert phase."""

from __future__ import annotations

import numpy as np
from utils.audio.invert_phase import invert_phase


def test_invert_phase():
    x = np.array([0.5, -0.25], dtype=np.float32)
    y = invert_phase(x)
    assert float(y[0]) == -0.5 and float(y[1]) == 0.25
