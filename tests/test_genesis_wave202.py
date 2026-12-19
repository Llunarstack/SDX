"""Genesis wave 202: trim_to_length."""

from __future__ import annotations

import numpy as np
from utils.audio.trim_to_length import trim_to_length


def test_trim_to_length():
    x = np.arange(10, dtype=np.float32)
    assert len(trim_to_length(x, 4, mode="start")) == 4
    assert len(trim_to_length(x, 20, mode="center")) == 20
    assert trim_to_length(x, 4, mode="end")[-1] == 9
