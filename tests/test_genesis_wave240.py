"""Genesis wave 240: envelope follower."""

from __future__ import annotations

import numpy as np
from utils.audio.envelope_follower import envelope_follower


def test_envelope_follower():
    x = np.zeros(1000, dtype=np.float32)
    x[200:400] = 1.0
    env = envelope_follower(x, attack=0.5, release=0.02)  # per-sample coefficients: fast attack, slow release
    assert env[300] > env[100]
    assert env[800] < env[300]
