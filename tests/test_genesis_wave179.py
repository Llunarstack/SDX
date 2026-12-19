"""Genesis wave 179: SNR helper."""

from __future__ import annotations

import numpy as np
from utils.audio.snr import snr_db


def test_snr_db():
    ref = np.ones(100, dtype=np.float32)
    assert snr_db(ref, ref) > 80
    noisy = ref + 0.1
    assert 10 < snr_db(ref, noisy) < 40
