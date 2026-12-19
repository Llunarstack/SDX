"""Genesis wave 598: peak_db."""

from __future__ import annotations

import numpy as np
from utils.audio.peak_db import peak_db


def test_peak_db():
    assert abs(peak_db(np.array([1.0, 0.5])) - 0.0) < 1e-9
