"""Genesis wave 302: click train."""

from __future__ import annotations

import numpy as np
from utils.audio.click_train import click_train


def test_click_train():
    x = click_train(n=500, period=100, amp=1.0, width=2)
    assert float(x[0]) == 1.0 and float(x[2]) == 0.0
    assert int(np.sum(x > 0.5)) == 10
