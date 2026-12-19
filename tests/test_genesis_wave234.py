"""Genesis wave 234: concat audio."""

from __future__ import annotations

import numpy as np
from utils.audio.concat_audio import concat_audio


def test_concat_audio():
    a = np.ones(10, dtype=np.float32)
    b = np.ones(5, dtype=np.float32) * 2
    y = concat_audio([a, b], gap_samples=3)
    assert len(y) == 18
    assert float(y[12]) == 0.0
