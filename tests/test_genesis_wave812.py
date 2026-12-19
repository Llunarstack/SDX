"""Genesis wave 812: percentile_luma, mad, count_unique, floor_div, reverse_tokens, iqr, frequencies."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.count_unique import count_unique
from pipelines.video.frequencies import frequencies
from utils.audio.iqr_signal import iqr_signal
from utils.audio.mad_signal import mad_signal
from utils.generation.percentile_luma import percentile_luma
from utils.prompt.reverse_tokens import reverse_tokens
from utils.world.floor_div import floor_div


def test_wave812():
    img = Image.new("RGB", (2, 2), (50, 50, 50))
    assert abs(percentile_luma(img, 50) - 50.0) < 1e-6
    assert abs(mad_signal(np.array([1.0, 2.0, 3.0])) - 1.0) < 1e-6
    assert count_unique([1, 1, 2]) == 2
    assert floor_div(7, 2) == 3.0
    assert reverse_tokens(["a", "b", "c"]) == ["c", "b", "a"]
    assert abs(iqr_signal(np.array([1.0, 2.0, 3.0, 4.0, 5.0])) - 2.0) < 1e-5
    assert frequencies(["a", "a", "b"]) == {"a": 2, "b": 1}
