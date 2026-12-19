"""Genesis wave 821: sinc, find/count token, score max/min, shadow, peak_frames, running_mean, gaussian."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.running_mean import running_mean
from utils.agentic.score_max import score_max
from utils.agentic.score_min import score_min
from utils.audio.peak_frames import peak_frames
from utils.generation.shadow_mean import shadow_mean
from utils.prompt.count_token import count_token
from utils.prompt.find_token import find_token
from utils.world.gaussian import gaussian
from utils.world.sinc import sinc


def test_wave821():
    assert abs(sinc(0.0) - 1.0) < 1e-12
    assert find_token(["a", "b", "c"], "b") == 1
    assert find_token(["a"], "z") == -1
    assert count_token(["a", "b", "a"], "a") == 2
    assert score_max([1.0, 5.0, 3.0]) == 5.0
    assert score_min([1.0, 5.0, 3.0]) == 1.0
    dark = Image.new("RGB", (2, 2), (20, 20, 20))
    assert abs(shadow_mean(dark, threshold=55) - 20.0) < 1e-6
    peaks = peak_frames(np.array([0.5, -1.0, 0.2, 0.1], dtype=np.float32), frame=2)
    assert abs(float(peaks[0]) - 1.0) < 1e-6 and abs(float(peaks[1]) - 0.2) < 1e-6
    assert running_mean([2.0, 4.0, 6.0]) == [2.0, 3.0, 4.0]
    assert abs(gaussian(0.0) - 1.0) < 1e-12
