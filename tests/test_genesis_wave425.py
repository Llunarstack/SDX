"""Genesis wave 425: log_rms."""

from __future__ import annotations

import numpy as np
from utils.audio.log_rms import log_rms


def test_log_rms():
    assert abs(log_rms(np.ones(10)) - 0.0) < 1e-9
