"""Genesis wave 516: sidechain_duck."""

from __future__ import annotations

import numpy as np
from utils.audio.sidechain_duck import sidechain_duck


def test_sidechain_duck():
    bed = np.ones(200, dtype=np.float32)
    key = np.concatenate([np.zeros(100), np.ones(100)]).astype(np.float32)
    y = sidechain_duck(bed, key, amount=0.9, threshold=0.05)
    assert float(y[-1]) < float(y[0])
