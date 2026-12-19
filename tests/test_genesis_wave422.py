"""Genesis wave 422: power."""

from __future__ import annotations

import numpy as np
from utils.audio.power import power


def test_power():
    assert abs(power(np.ones(10) * 2) - 4.0) < 1e-9
