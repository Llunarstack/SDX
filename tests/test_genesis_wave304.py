"""Genesis wave 304: log-mag collate."""

from __future__ import annotations

import numpy as np
from training.audio_batch_collate import collate_log_mag


def test_collate_log_mag():
    t = np.linspace(0, 1, 2048, dtype=np.float32)
    x = np.sin(2 * np.pi * 8 * t)
    batch = collate_log_mag([x], freq=32, time=32)
    assert batch.spec.shape == (1, 2, 32, 32)
