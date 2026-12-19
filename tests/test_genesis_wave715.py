"""Genesis wave 715: sample_count."""

from __future__ import annotations

import numpy as np
from utils.audio.sample_count import sample_count


def test_sample_count():
    assert sample_count(np.zeros(10)) == 10
    assert sample_count(np.zeros((2, 8))) == 8
