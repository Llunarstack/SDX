"""Genesis wave 490: onset_strength."""

from __future__ import annotations

import numpy as np
from utils.audio.onset_strength import onset_strength


def test_onset_strength():
    x = np.concatenate([np.zeros(512), np.ones(512)]).astype(np.float32)
    y = onset_strength(x, window=256, hop=256)
    assert y.size >= 2
    assert float(y.max()) >= 0.0
