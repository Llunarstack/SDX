"""Genesis wave 372: fx_chain."""

from __future__ import annotations

import numpy as np
from utils.audio.fx_chain import fx_chain
from utils.audio.invert_phase import invert_phase
from utils.audio.peak_normalize import peak_normalize


def test_fx_chain():
    x = np.array([0.0, 0.5, -0.25], dtype=np.float32)
    y = fx_chain(x, invert_phase, lambda z: peak_normalize(z, peak=1.0))
    assert abs(float(np.max(np.abs(y))) - 1.0) < 1e-5
