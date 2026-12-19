"""Genesis wave 539: hamming_window_apply."""

from __future__ import annotations

import numpy as np
from utils.audio.hamming_window_apply import hamming_window_apply


def test_hamming_window_apply():
    y = hamming_window_apply(np.ones(16, dtype=np.float32))
    assert float(y[0]) < float(y[8])
