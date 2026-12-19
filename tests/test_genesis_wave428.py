"""Genesis wave 428: log_peak."""

from __future__ import annotations

import numpy as np
from utils.audio.log_peak import log_peak


def test_log_peak():
    assert abs(log_peak(np.array([1.0, 0.5])) - 0.0) < 1e-9
