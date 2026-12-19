"""Genesis wave 822: stereo balance/width, ema, sigmoid, slice, score_range, luma_cv, entropy alias."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.ema_frames import ema_frames
from utils.agentic.score_range import score_range
from utils.audio.stereo_balance import stereo_balance
from utils.audio.stereo_width import stereo_width
from utils.generation.luma_cv import luma_cv
from utils.generation.luma_histogram_entropy import luma_histogram_entropy
from utils.prompt.slice_tokens import slice_tokens
from utils.world.sigmoid import sigmoid


def test_wave822():
    stereo = np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.float32)
    bal = stereo_balance(stereo, balance=1.0)
    assert abs(float(bal[0, 0])) < 1e-6 and abs(float(bal[1, 0]) - 1.0) < 1e-6
    wide = stereo_width(np.array([[1.0], [0.0]], dtype=np.float32), width=0.0)
    assert abs(float(wide[0, 0]) - float(wide[1, 0])) < 1e-6
    assert ema_frames([0.0, 1.0], alpha=1.0) == [0.0, 1.0]
    assert abs(sigmoid(0.0) - 0.5) < 1e-12
    assert slice_tokens(["a", "b", "c"], 1, 3) == ["b", "c"]
    assert abs(score_range([1.0, 4.0, 2.0]) - 3.0) < 1e-12
    flat = Image.new("RGB", (2, 2), (50, 50, 50))
    assert abs(luma_cv(flat)) < 1e-6
    assert abs(luma_histogram_entropy(flat)) < 1e-9
