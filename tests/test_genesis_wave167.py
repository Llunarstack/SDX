"""Genesis wave 167: Hann COLA check."""

from __future__ import annotations

import numpy as np
from utils.audio.window_check import cola_gain, is_cola, periodic_hann


def test_hann_cola():
    w = periodic_hann(256)
    assert is_cola(w, hop=128)
    assert cola_gain(w, hop=128) > 0
    assert not is_cola(w, hop=200)
    # endpoint-zero symmetric hann fails amplitude COLA at n/2
    assert not is_cola(np.hanning(256), hop=128)
