"""Genesis wave 668: reverse_audio."""

from __future__ import annotations

import numpy as np
from utils.audio.reverse_audio import reverse_audio


def test_reverse_audio():
    assert reverse_audio(np.array([1.0, 2.0, 3.0])).tolist() == [3.0, 2.0, 1.0]
