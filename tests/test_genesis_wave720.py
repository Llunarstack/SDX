"""Genesis wave 720: snr_proxy."""

from __future__ import annotations

import numpy as np
from utils.audio.snr_proxy import snr_proxy


def test_snr_proxy():
    x = np.concatenate([np.ones(100) * 0.01, np.ones(100)]).astype(np.float32)
    assert snr_proxy(x) > 0
