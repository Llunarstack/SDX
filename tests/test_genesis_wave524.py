"""Genesis wave 524: dc_offset_remove."""

from __future__ import annotations

import numpy as np
from utils.audio.dc_offset_remove import dc_offset_remove


def test_dc_offset_remove():
    x = np.ones(10, dtype=np.float32) * 0.5
    y = dc_offset_remove(x)
    assert abs(float(np.mean(y))) < 1e-6
