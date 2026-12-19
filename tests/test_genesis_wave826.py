"""Genesis wave 826: elu, token_at, pass_rate, luma_iqr, stereo_mean, clamp_frames, softplus, token_len."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image
from pipelines.video.clamp_frames import clamp_frames
from utils.agentic.score_pass_rate import score_pass_rate
from utils.audio.stereo_to_mono_mean import stereo_to_mono_mean
from utils.generation.luma_iqr import luma_iqr
from utils.prompt.token_at import token_at
from utils.prompt.token_len import token_len
from utils.world.elu import elu
from utils.world.softplus import softplus


def test_wave826():
    assert abs(elu(2.0) - 2.0) < 1e-12
    assert elu(-1.0) < 0.0
    assert token_at(["a", "b", "c"], 1) == "b"
    assert token_at(["a"], 5) == ""
    assert abs(score_pass_rate([0.2, 0.6, 0.9], threshold=0.5) - 2.0 / 3.0) < 1e-12
    flat = Image.new("RGB", (2, 2), (40, 40, 40))
    assert abs(luma_iqr(flat)) < 1e-6
    mono = stereo_to_mono_mean(np.array([[1.0], [3.0]], dtype=np.float32))
    assert abs(float(mono[0]) - 2.0) < 1e-6
    assert clamp_frames([-1.0, 0.5, 2.0], 0.0, 1.0) == [0.0, 0.5, 1.0]
    assert abs(softplus(0.0) - math.log(2.0)) < 1e-12
    assert token_len(["a", " ", "b"]) == 2
