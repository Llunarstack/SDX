"""Genesis wave 747: has_nan / has_inf / sanitize."""

from __future__ import annotations

import numpy as np
from utils.audio.has_inf import has_inf
from utils.audio.has_nan import has_nan
from utils.audio.sanitize import sanitize


def test_nan_inf_sanitize():
    x = np.array([1.0, np.nan, np.inf], dtype=np.float32)
    assert has_nan(x) is True
    assert has_inf(x) is True
    y = sanitize(x)
    assert has_nan(y) is False and has_inf(y) is False
