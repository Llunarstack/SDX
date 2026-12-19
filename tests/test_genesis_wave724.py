"""Genesis wave 724: to_float32."""

from __future__ import annotations

import numpy as np
from utils.audio.to_float32 import to_float32


def test_to_float32():
    y = to_float32(np.array([1, 2], dtype=np.int16))
    assert y.dtype == np.float32
