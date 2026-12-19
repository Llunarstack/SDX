"""Genesis wave 862: soft_light, saturate, safe_var, diagonal, caret, tanimoto."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image
from pipelines.video.safe_var_frames import safe_var_frames
from utils.agentic.score_tanimoto import score_tanimoto
from utils.audio.saturate_tanh import saturate_tanh
from utils.generation.blend_rgb_soft_light import blend_rgb_soft_light
from utils.prompt.caret_join import caret_join
from utils.world.diagonal_bbox2 import diagonal_bbox2


def test_wave862():
    a = Image.new("RGB", (1, 1), (128, 128, 128))
    b = Image.new("RGB", (1, 1), (200, 200, 200))
    assert blend_rgb_soft_light(a, b).mode == "RGB"
    sat = saturate_tanh(np.array([10.0], dtype=np.float32), drive=1.0)
    assert abs(float(sat[0]) - 1.0) < 1e-3
    assert abs(safe_var_frames([1.0, math.nan, 1.0])) < 1e-12
    assert abs(diagonal_bbox2(0, 0, 3, 4) - 5.0) < 1e-12
    assert caret_join(["a", "b"]) == "a^b"
    assert abs(score_tanimoto([1.0, 0.0], [1.0, 0.0]) - 1.0) < 1e-12
