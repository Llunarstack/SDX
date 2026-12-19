"""Genesis wave 543: blackman_window_apply."""

from __future__ import annotations

import numpy as np
from utils.audio.blackman_window_apply import blackman_window_apply


def test_blackman_window_apply():
    y = blackman_window_apply(np.ones(32, dtype=np.float32))
    assert float(y[0]) < float(y[16])
