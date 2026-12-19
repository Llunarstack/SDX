"""Genesis wave 865: linear_dodge, waveshape_abs, safe_energy, diou, underscore, kendall."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image
from pipelines.video.safe_energy_frames import safe_energy_frames
from utils.agentic.score_kendall import score_kendall
from utils.audio.waveshape_abs import waveshape_abs
from utils.generation.blend_rgb_linear_dodge import blend_rgb_linear_dodge
from utils.prompt.underscore_join import underscore_join
from utils.world.diou_bbox2 import diou_bbox2


def test_wave865():
    a = Image.new("RGB", (1, 1), (100, 0, 0))
    b = Image.new("RGB", (1, 1), (50, 0, 0))
    assert blend_rgb_linear_dodge(a, b).getpixel((0, 0)) == (150, 0, 0)
    w = waveshape_abs(np.array([1.0, -2.0], dtype=np.float32))
    assert w.tolist() == [1.0, 2.0]
    assert abs(safe_energy_frames([1.0, math.nan, 2.0]) - 5.0) < 1e-12
    assert abs(diou_bbox2((0, 0, 1, 1), (0, 0, 1, 1)) - 1.0) < 1e-12
    assert underscore_join(["a", "b"]) == "a_b"
    assert abs(score_kendall([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) - 1.0) < 1e-12
