"""Genesis wave 760: replace_nonfinite."""

from __future__ import annotations

import numpy as np
from utils.audio.replace_nonfinite import replace_nonfinite


def test_replace_nonfinite():
    x = np.array([1.0, np.nan, np.inf], dtype=np.float32)
    y = replace_nonfinite(x, fill=-1.0)
    assert y.tolist() == [1.0, -1.0, -1.0]
