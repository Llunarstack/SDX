"""Genesis wave 393: swap LR."""

from __future__ import annotations

import numpy as np
from utils.audio.swap_lr import swap_lr


def test_swap_lr():
    st = np.stack([np.ones(4), np.zeros(4)], axis=0).astype(np.float32)
    sw = swap_lr(st)
    assert float(sw[0].mean()) == 0.0 and float(sw[1].mean()) == 1.0
