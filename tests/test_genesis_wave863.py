"""Genesis wave 863: color_dodge, cubic, safe_sum, iou, percent, pearson."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image
from pipelines.video.safe_sum_frames import safe_sum_frames
from utils.agentic.score_pearson import score_pearson
from utils.audio.waveshape_cubic import waveshape_cubic
from utils.generation.blend_rgb_color_dodge import blend_rgb_color_dodge
from utils.prompt.percent_join import percent_join
from utils.world.iou_bbox2 import iou_bbox2


def test_wave863():
    a = Image.new("RGB", (1, 1), (128, 0, 0))
    b = Image.new("RGB", (1, 1), (128, 0, 0))
    assert blend_rgb_color_dodge(a, b).mode == "RGB"
    w = waveshape_cubic(np.array([0.0, 1.0], dtype=np.float32))
    assert abs(float(w[0])) < 1e-6 and abs(float(w[1]) - 2.0 / 3.0) < 1e-5
    assert abs(safe_sum_frames([1.0, math.nan, 2.0]) - 3.0) < 1e-12
    assert abs(iou_bbox2((0, 0, 2, 2), (1, 1, 3, 3)) - 1.0 / 7.0) < 1e-12
    assert percent_join(["50", "ok"]) == "50%ok"
    assert abs(score_pearson([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) - 1.0) < 1e-12
