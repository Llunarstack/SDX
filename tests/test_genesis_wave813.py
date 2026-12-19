"""Genesis wave 813: entropy/skew/mode/ceil_div/unique_tokens/kurtosis/first_last/range_luma."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.first_last import first_last
from pipelines.video.mode_value import mode_value
from utils.audio.kurtosis_signal import kurtosis_signal
from utils.audio.skew_signal import skew_signal
from utils.generation.entropy_luma import entropy_luma
from utils.generation.range_luma import range_luma
from utils.prompt.unique_tokens import unique_tokens
from utils.world.ceil_div import ceil_div


def test_wave813():
    flat = Image.new("RGB", (4, 4), (10, 10, 10))
    assert abs(entropy_luma(flat)) < 1e-9
    assert abs(skew_signal(np.array([1.0, 2.0, 3.0, 100.0]))) > 0.0
    assert mode_value([1, 2, 2, 3]) == 2
    assert ceil_div(7, 2) == 4.0
    assert unique_tokens(["a", "b", "a", "c"]) == ["a", "b", "c"]
    assert isinstance(kurtosis_signal(np.array([1.0, 2.0, 3.0, 4.0, 5.0])), float)
    assert first_last([10, 20, 30]) == (10, 30)
    graded = Image.new("L", (2, 1))
    graded.putpixel((0, 0), 0)
    graded.putpixel((1, 0), 100)
    assert abs(range_luma(graded) - 100.0) < 1e-6
