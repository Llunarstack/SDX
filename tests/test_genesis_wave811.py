"""Genesis wave 811: mean/std luma, zscore, sliding_reduce, recip01, sort_tokens, min_max_scale."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.sliding_reduce import sliding_reduce
from utils.audio.min_max_scale import min_max_scale
from utils.audio.zscore_signal import zscore_signal
from utils.generation.mean_luma import mean_luma
from utils.generation.std_luma import std_luma
from utils.prompt.sort_tokens import sort_tokens
from utils.world.recip01 import recip01


def test_wave811():
    img = Image.new("RGB", (4, 4), (100, 100, 100))
    assert abs(mean_luma(img) - 100.0) < 1e-6
    assert abs(std_luma(img)) < 1e-6
    z = zscore_signal(np.array([1.0, 2.0, 3.0]))
    assert abs(float(np.mean(z))) < 1e-5
    assert sliding_reduce([1, 2, 3, 4], 2, sum) == [3, 5, 7]
    assert abs(recip01(4) - 0.25) < 1e-12
    assert sort_tokens(["c", "a", "b"]) == ["a", "b", "c"]
    assert min_max_scale(np.array([2.0, 4.0, 6.0])).tolist() == [0.0, 0.5, 1.0]
