"""Genesis wave 810: histograms / accumulate / signbit / map_tokens / percentile / pairwise."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.accumulate import accumulate
from pipelines.video.pairwise_map import pairwise_map
from utils.audio.histogram_signal import histogram_signal
from utils.audio.percentile_signal import percentile_signal
from utils.generation.histogram_luma import histogram_luma
from utils.prompt.map_tokens import map_tokens
from utils.world.signbit import signbit


def test_wave810():
    hist = histogram_luma(Image.new("RGB", (4, 4), (10, 10, 10)))
    assert hist.shape == (256,) and int(hist[10]) == 16
    assert int(histogram_signal(np.array([0.0, 0.5, 1.0]), bins=2, lo=0, hi=1).sum()) == 3
    assert accumulate([1, 2, 3], lambda a, b: a + b) == [1, 3, 6]
    assert signbit(-0.0) is True
    assert map_tokens(["a"], str.upper) == ["A"]
    assert abs(percentile_signal(np.array([0.0, 1.0, 2.0, 3.0]), 50) - 1.5) < 1e-6
    assert pairwise_map([1, 2, 3], lambda a, b: a + b) == [3, 5]
