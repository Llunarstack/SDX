"""Genesis wave 410: peak."""

from __future__ import annotations

import numpy as np
from utils.audio.peak import peak


def test_peak():
    assert abs(peak(np.array([0.1, -0.7, 0.2])) - 0.7) < 1e-6
