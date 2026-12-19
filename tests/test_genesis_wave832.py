"""Genesis wave 832: rgb_mean/std, trim/pad silence, sqrt/log1p, mse/mae, union/symdiff, means."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image
from pipelines.video.log1p_frames import log1p_frames
from pipelines.video.sqrt_frames import sqrt_frames
from utils.agentic.score_geometric_mean import score_geometric_mean
from utils.agentic.score_harmonic_mean import score_harmonic_mean
from utils.audio.pad_silence import pad_silence
from utils.audio.trim_silence import trim_silence
from utils.generation.rgb_mean import rgb_mean
from utils.generation.rgb_std import rgb_std
from utils.prompt.tokens_symmetric_diff import tokens_symmetric_diff
from utils.prompt.tokens_union import tokens_union
from utils.world.mae import mae
from utils.world.mse import mse


def test_wave832():
    img = Image.new("RGB", (2, 2), (10, 20, 30))
    assert rgb_mean(img) == (10.0, 20.0, 30.0)
    assert rgb_std(img) == (0.0, 0.0, 0.0)
    trimmed = trim_silence(np.array([0.0, 0.0, 1.0, 0.5, 0.0], dtype=np.float32), threshold=0.1)
    assert trimmed.tolist() == [1.0, 0.5]
    padded = pad_silence(np.array([1.0], dtype=np.float32), lead=1, trail=2)
    assert padded.tolist() == [0.0, 1.0, 0.0, 0.0]
    assert abs(sqrt_frames([4.0, 9.0])[1] - 3.0) < 1e-12
    assert abs(log1p_frames([math.e - 1.0])[0] - 1.0) < 1e-9
    assert abs(mse(3.0, 1.0) - 4.0) < 1e-12
    assert abs(mae(3.0, 1.0) - 2.0) < 1e-12
    assert tokens_union(["a"], ["b"]) == {"a", "b"}
    assert tokens_symmetric_diff(["a", "b"], ["b", "c"]) == {"a", "c"}
    assert abs(score_harmonic_mean([1.0, 1.0]) - 1.0) < 1e-12
    assert abs(score_geometric_mean([1.0, 4.0]) - 2.0) < 1e-12
