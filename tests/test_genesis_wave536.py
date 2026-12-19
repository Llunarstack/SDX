"""Genesis wave 536: rect_window."""

from __future__ import annotations

import numpy as np
from utils.audio.rect_window import rect_window


def test_rect_window():
    x = np.array([1.0, 2.0], dtype=np.float32)
    y = rect_window(x)
    assert y.tolist() == [1.0, 2.0]
    assert y is not x
