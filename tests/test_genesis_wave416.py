"""Genesis wave 416: crest factor."""

from __future__ import annotations

import numpy as np
from utils.audio.crest import crest_factor


def test_crest_factor():
    x = np.array([1.0, -1.0, 0.0, 0.0], dtype=np.float32)
    assert crest_factor(x) > 1.0
