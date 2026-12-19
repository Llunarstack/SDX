"""Genesis wave 824: delta_decode, relu/leaky, ends_with, score_clip, luma_skew, pan, quantize."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.delta_decode import delta_decode
from pipelines.video.delta_encode import delta_encode
from pipelines.video.quantize_levels import quantize_levels
from utils.agentic.score_clip import score_clip
from utils.audio.pan_mono import pan_mono
from utils.generation.luma_skew import luma_skew
from utils.prompt.ends_with_token import ends_with_token
from utils.world.leaky_relu import leaky_relu
from utils.world.relu import relu


def test_wave824():
    src = [10.0, 12.0, 15.0]
    assert delta_decode(delta_encode(src)) == src
    assert relu(-1.0) == 0.0 and relu(2.0) == 2.0
    assert abs(leaky_relu(-2.0, alpha=0.1) + 0.2) < 1e-12
    assert ends_with_token(["a", "b"], "b")
    assert score_clip([-1.0, 0.5, 2.0], 0.0, 1.0) == [0.0, 0.5, 1.0]
    flat = Image.new("RGB", (2, 2), (10, 10, 10))
    assert abs(luma_skew(flat)) < 1e-9
    stereo = pan_mono(np.array([1.0], dtype=np.float32), pan=0.0)
    assert stereo.shape == (1, 2)
    assert abs(float(stereo[0, 0]) - float(stereo[0, 1])) < 1e-5
    assert quantize_levels([0.0, 0.5, 1.0], 3) == [0.0, 0.5, 1.0]
