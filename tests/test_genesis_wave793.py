"""Genesis wave 793: std_signal / reversed_copy / min2 / max2."""

from __future__ import annotations

import numpy as np
from pipelines.video.reversed_copy import reversed_copy
from utils.audio.std_signal import std_signal
from utils.world.max2 import max2
from utils.world.min2 import min2


def test_wave793():
    assert std_signal(np.array([1.0, 1.0, 1.0])) == 0.0
    assert reversed_copy([1, 2, 3]) == [3, 2, 1]
    assert min2(3, 1) == 1.0
    assert max2(3, 1) == 3.0
