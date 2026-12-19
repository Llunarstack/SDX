"""Genesis wave 797: var_signal / len_safe / neg / lower_tokens."""

from __future__ import annotations

import numpy as np
from pipelines.video.len_safe import len_safe
from utils.audio.var_signal import var_signal
from utils.prompt.lower_tokens import lower_tokens
from utils.world.neg import neg


def test_wave797():
    assert abs(var_signal(np.array([1.0, 1.0, 1.0]))) < 1e-9
    assert len_safe(None) == 0 and len_safe([1, 2]) == 2
    assert neg(3) == -3.0
    assert lower_tokens(["A", "B"]) == ["a", "b"]
