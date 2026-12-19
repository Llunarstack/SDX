"""Genesis wave 505: envelope_adsr."""

from __future__ import annotations

import numpy as np
from utils.audio.envelope_adsr import envelope_adsr


def test_envelope_adsr():
    x = np.ones(500, dtype=np.float32)
    y = envelope_adsr(x, attack=50, decay=50, sustain=0.5, release=50)
    assert y[0] == 0.0
    assert y[-1] == 0.0
    assert float(y[200]) <= 1.0
