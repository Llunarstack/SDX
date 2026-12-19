"""Genesis wave 547: rms_gate."""

from __future__ import annotations

import numpy as np
from utils.audio.rms_gate import rms_gate


def test_rms_gate():
    x = np.concatenate([np.zeros(300), np.ones(300)]).astype(np.float32) * 0.5
    y = rms_gate(x, threshold=0.1, window=64, hop=32)
    assert float(np.mean(np.abs(y[:100]))) < 0.05
