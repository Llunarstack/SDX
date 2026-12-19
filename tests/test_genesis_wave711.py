"""Genesis wave 711: duration_seconds."""

from __future__ import annotations

import numpy as np
from utils.audio.duration_seconds import duration_seconds


def test_duration_seconds():
    assert abs(duration_seconds(np.zeros(48000), sr=48000) - 1.0) < 1e-9
