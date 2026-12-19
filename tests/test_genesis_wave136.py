"""Genesis wave 136: onset detection."""

from __future__ import annotations

import numpy as np
from utils.audio.onset import detect_onsets, frame_energy


def test_onset_on_clicks():
    sr = 8000
    x = np.zeros(sr, dtype=np.float32)
    # three impulses
    for idx in (1000, 3000, 5500):
        x[idx : idx + 32] = 1.0
    eng = frame_energy(x, frame=256, hop=128)
    assert eng.max() > eng.min()
    times = detect_onsets(x, sr=sr, frame=256, hop=128, threshold=0.2, min_gap_sec=0.05)
    assert len(times) >= 2
