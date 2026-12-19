"""Genesis wave 805: diff_signal / span / square / strip_tokens / cumsum."""

from __future__ import annotations

import numpy as np
from pipelines.video.span import span
from utils.audio.cumsum_signal import cumsum_signal
from utils.audio.diff_signal import diff_signal
from utils.prompt.strip_tokens import strip_tokens
from utils.world.square import square


def test_wave805():
    assert diff_signal(np.array([1.0, 3.0, 6.0])).tolist() == [2.0, 3.0]
    a, b = span([1, 2, 0, 3], lambda x: x > 0)
    assert a == [1, 2] and b == [0, 3]
    assert square(4) == 16.0
    assert strip_tokens([" a ", "", "b"]) == ["a", "b"]
    assert cumsum_signal(np.array([1.0, 2.0, 3.0])).tolist() == [1.0, 3.0, 6.0]
