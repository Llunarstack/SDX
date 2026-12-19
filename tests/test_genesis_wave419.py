"""Genesis wave 419: energy."""

from __future__ import annotations

import numpy as np
from utils.audio.energy import energy


def test_energy():
    assert abs(energy(np.ones(4)) - 4.0) < 1e-9
