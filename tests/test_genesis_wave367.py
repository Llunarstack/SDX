"""Genesis wave 367: sidechain."""

from __future__ import annotations

import numpy as np
from utils.audio.sidechain import sidechain


def test_sidechain():
    carrier = np.ones(1000, dtype=np.float32)
    key = np.zeros(1000, dtype=np.float32)
    key[200:400] = 1.0
    y = sidechain(carrier, key, sr=1000, amount=0.9)
    assert float(y[300]) < float(y[50])
