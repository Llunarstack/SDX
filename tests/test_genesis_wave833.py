"""Genesis wave 833: gray weights, reverse, exp, rmse, issubset, softmax."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image
from pipelines.video.exp_frames import exp_frames
from utils.agentic.score_softmax import score_softmax
from utils.audio.reverse_signal import reverse_signal
from utils.generation.rgb_to_gray_weights import rgb_to_gray_weights
from utils.prompt.tokens_issubset import tokens_issubset
from utils.world.rmse import rmse


def test_wave833():
    img = Image.new("RGB", (1, 1), (255, 0, 0))
    gray = rgb_to_gray_weights(img, wr=1.0, wg=0.0, wb=0.0)
    assert gray.getpixel((0, 0)) == 255
    rev = reverse_signal(np.array([1.0, 2.0, 3.0], dtype=np.float32))
    assert rev.tolist() == [3.0, 2.0, 1.0]
    assert abs(exp_frames([0.0])[0] - 1.0) < 1e-12
    assert abs(rmse(5.0, 1.0) - 4.0) < 1e-12
    assert tokens_issubset(["a"], ["a", "b"])
    assert not tokens_issubset(["a", "c"], ["a", "b"])
    sm = score_softmax([0.0, 0.0])
    assert abs(sm[0] - 0.5) < 1e-12 and abs(sm[1] - 0.5) < 1e-12
    assert abs(sum(score_softmax([1.0, 2.0, 3.0])) - 1.0) < 1e-12
    _ = math.e  # keep import used if ruff complains elsewhere
