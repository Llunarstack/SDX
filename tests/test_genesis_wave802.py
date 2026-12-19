"""Genesis wave 802: upper_tokens / band_count / median_signal / shuffle_copy."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.shuffle_copy import shuffle_copy
from utils.audio.median_signal import median_signal
from utils.generation.band_count import band_count
from utils.prompt.upper_tokens import upper_tokens


def test_wave802():
    assert upper_tokens(["ab"]) == ["AB"]
    assert band_count(Image.new("RGB", (1, 1))) == 3
    assert abs(median_signal(np.array([1.0, 3.0, 2.0])) - 2.0) < 1e-6
    assert sorted(shuffle_copy([1, 2, 3], seed=1)) == [1, 2, 3]
